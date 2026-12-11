"""Validation-only selection, full training-history calibration, durable resume."""
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.forecast_runtime import RuntimeMeter, rng_state, restore_rng, save_json, save_torch
from utils.tools import adjust_learning_rate, visual


class Exp_Hilbert_Multiscale(Exp_Long_Term_Forecast):
    def _initialize_phase_basis(self, train_data):
        model = self.model
        if not model.use_svd or bool((model.selected_rank > 0).all()):
            return
        series = np.ascontiguousarray(train_data.data_x, dtype=np.float32)
        identity = dict(seq_len=model.seq_len, channels=model.enc_in, betas=model.config_record['ema_betas'],
                        energy=model.energy_threshold, channel_order=model.config_record['channel_order'],
                        calibration_version=1)
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode() + series.tobytes()).hexdigest()
        cache_dir = Path(getattr(self.args, 'basis_cache_dir', './checkpoints/hilbert_multiscale_basis'))
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / (digest + '.pth')
        keys = ('shared_basis', 'selected_rank', 'captured_energy', 'basis_phase_mean', 'basis_window_count')
        # Concurrent trials of the same dataset/L calibrate once. Cache keys
        # include every training value, channel order and fixed decomposition.
        with cache.with_suffix('.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if cache.exists():
                state = torch.load(cache, map_location='cpu', weights_only=False)
                for key in keys:
                    getattr(model, key).copy_(state[key])
                print('Loaded calibration cache:', cache, flush=True)
            else:
                print(f'Calibrating all {len(series) - model.seq_len + 1} training histories', flush=True)
                model.calibrate(series, self.args.phase_init_batch_size)
                save_torch(cache, {key: getattr(model, key).cpu().clone() for key in keys})
        print('Calibration ranks:', model.selected_rank.tolist(), 'energy:', model.captured_energy.tolist(),
              'windows:', model.basis_window_count.item(), flush=True)

    def _batch(self, batch):
        x, y = batch[:2]
        return x.float().to(self.device), y[:, -self.args.pred_len:, :].float().to(self.device)

    @torch.no_grad()
    def _evaluate(self, loader, meter=None):
        self.model.eval()
        sums, count = np.zeros(2, dtype=np.float64), 0
        for batch in loader:
            x, y = self._batch(batch)
            if meter:
                meter.start()
            prediction = self.model(x)
            if meter:
                meter.stop(len(x))
            error = (prediction - y).double()
            sums += [error.square().sum().item(), error.abs().sum().item()]
            count += y.numel()
        if not count or not np.isfinite(sums).all():
            raise ValueError('Empty evaluation loader or nonfinite metrics')
        return dict(mse=float(sums[0] / count), mae=float(sums[1] / count))

    def train(self, setting):
        if self.args.use_multi_gpu or self.args.features != 'M' or self.args.augmentation_ratio:
            raise ValueError('Multiscale runner uses one GPU per process, M features, no augmentation')
        train_data, _ = self._get_data('train')
        _, val_loader = self._get_data('val')
        self.model.config_record['channel_order'] = train_data.channel_order
        path = Path(self.args.checkpoints) / setting
        path.mkdir(parents=True, exist_ok=True)
        log_path = Path(self.args.log_dir) / setting
        log_path.mkdir(parents=True, exist_ok=True)
        last_path = path / 'last.pth'
        optimizer = self._select_optimizer()
        epoch = step = bad_epochs = 0
        best_loss, best_epoch, best_state = float('inf'), 0, None
        history, running = [], [0., 0., 0]
        completed = False
        resume_rng = None
        # Scheduling/device/output paths may change, scientific settings may not.
        signature_keys = ('model', 'seq_len', 'pred_len', 'enc_in', 'd_model', 'dropout',
                          'learning_rate', 'batch_size', 'random_seed', 'phase_energy',
                          'train_epochs', 'patience', 'lradj', 'weight_decay', 'grad_clip',
                          'root_path', 'data_path')
        signature = {key: getattr(self.args, key) for key in signature_keys}
        signature['training_data_sha256'] = hashlib.sha256(
            np.ascontiguousarray(train_data.data_x, dtype=np.float32).tobytes()).hexdigest()
        signature['channel_order'] = train_data.channel_order
        if getattr(self.args, 'resume', False) and last_path.exists():
            state = torch.load(last_path, map_location='cpu', weights_only=False)
            if state['signature'] != signature:
                raise ValueError('Resume configuration differs; choose a new run directory')
            self.model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            epoch, step = state['epoch'], state['step']
            best_loss, best_epoch, best_state = state['best_loss'], state['best_epoch'], state['best_state']
            history, running, bad_epochs = state['history'], state['running'], state['bad_epochs']
            completed, resume_rng = state['completed'], state['rng']
            print(f'Resuming epoch={epoch + 1}, next_batch={step}, completed={completed}', flush=True)
        else:
            if last_path.exists():
                raise FileExistsError('Existing training state: enable --resume or use a new setting')
            self._initialize_phase_basis(train_data)
        meter = RuntimeMeter(self.model, self.device)
        saved_training_runtime = state.get('training_runtime') if resume_rng is not None else None
        already_completed = completed
        print('Model parameters:', meter.parameters, flush=True)

        def save_progress(done=False):
            save_torch(last_path, dict(signature=signature, model=self.model.state_dict(),
                       optimizer=optimizer.state_dict(), epoch=epoch, step=step, rng=rng_state(),
                       best_loss=best_loss, best_epoch=best_epoch, best_state=best_state, history=history,
                       bad_epochs=bad_epochs, running=running, completed=done,
                       training_runtime=meter.report()))

        if self.args.train_epochs < 1 or len(train_data) < 1:
            raise ValueError('Training needs positive epochs and nonempty data')
        while epoch < self.args.train_epochs and not completed:
            # Explicit deterministic permutation enables exact mid-epoch restart
            # without fetching skipped samples or consuming the model RNG.
            generator = torch.Generator().manual_seed(self.args.random_seed + epoch)
            indices = torch.randperm(len(train_data), generator=generator).tolist()
            loader = DataLoader(Subset(train_data, indices[step * self.args.batch_size:]),
                                batch_size=self.args.batch_size, num_workers=self.args.num_workers,
                                generator=generator, pin_memory=self.device.type == 'cuda')
            iterator = iter(loader)
            if resume_rng is not None:
                restore_rng(resume_rng)
                resume_rng = None
            self.model.train()
            started = time.perf_counter()
            for batch in iterator:
                x, y = self._batch(batch)
                optimizer.zero_grad(set_to_none=True)
                prediction = self.model(x)
                loss = (prediction - y).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                if self.args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                optimizer.step()
                running[0] += loss.item() * y.numel()
                running[1] += (prediction.detach() - y).abs().sum().item()
                running[2] += y.numel()
                step += 1
                meter.sample_memory()
                interval = getattr(self.args, 'resume_save_steps', 100)
                if interval > 0 and step % interval == 0:
                    save_progress()
                    print(f'Epoch {epoch + 1} batch {step}: MSE={loss.item():.7f}; resume saved', flush=True)
            val = self._evaluate(val_loader)
            improved = val['mse'] < best_loss
            if improved:
                best_loss, best_epoch = val['mse'], epoch + 1
                best_state = copy.deepcopy({k: v.cpu() if torch.is_tensor(v) else v
                                            for k, v in self.model.state_dict().items()})
                bad_epochs = 0
            else:
                bad_epochs += 1
            record = dict(epoch=epoch + 1, train_mse=running[0] / running[2],
                          train_mae=running[1] / running[2], validation_mse=val['mse'],
                          validation_mae=val['mae'], learning_rate=optimizer.param_groups[0]['lr'],
                          elapsed_seconds=time.perf_counter() - started)
            history.append(record)
            print(json.dumps(record), flush=True)
            epoch += 1
            step, running = 0, [0., 0., 0]
            adjust_learning_rate(optimizer, epoch, self.args)
            completed = epoch >= self.args.train_epochs or bad_epochs >= self.args.patience
            save_progress(completed)
        # last.pth contains the best weights as well as the latest weights;
        # a crash between file writes cannot produce an inconsistent winner.
        if best_state is None:
            raise RuntimeError('No completed training epoch')
        save_torch(path / 'checkpoint.pth', best_state)
        self.model.load_state_dict(best_state)
        training_runtime = saved_training_runtime if already_completed else meter.report()
        if saved_training_runtime and not already_completed:
            for key in ('gpu_peak_allocated_mib', 'gpu_peak_reserved_mib',
                        'gpu_peak_allocated_pct', 'gpu_device_used_peak_pct'):
                if saved_training_runtime.get(key) is not None:
                    training_runtime[key] = max(training_runtime[key] or 0, saved_training_runtime[key])
        inference_meter = RuntimeMeter(self.model, self.device)
        self.model.eval()
        with torch.no_grad():
            sample = self._batch(next(iter(val_loader)))[0]
            for _ in range(3):
                self.model(sample)
        best_val = self._evaluate(val_loader, inference_meter)
        self.training_summary = dict(setting=setting, completed=True, best_epoch=best_epoch,
                                     best_validation_loss=best_loss, best_validation_mae=best_val['mae'],
                                     selection_metric='validation MSE', history=history,
                                     checkpoint=str(path / 'checkpoint.pth'), parameters=meter.parameters,
                                     training_runtime=training_runtime, validation_runtime=inference_meter.report(),
                                     model_config=self.model.config_record, args=vars(self.args))
        if hasattr(train_data, 'scaler') and getattr(train_data, 'scale', False):
            self.training_summary['data_scaler'] = dict(
                mean=train_data.scaler.mean_.tolist(), scale=train_data.scaler.scale_.tolist(),
                channel_order=train_data.channel_order)
        for destination in (path, log_path):
            save_json(destination / 'training_summary.json', self.training_summary)
        print('TRAIN SUMMARY:', json.dumps(self.training_summary, default=str), flush=True)
        return self.model

    @torch.no_grad()
    def test(self, setting, test=0):
        if test:
            self.model.load_state_dict(torch.load(Path(self.args.checkpoints) / setting / 'checkpoint.pth',
                                                 map_location=self.device, weights_only=False))
        data, loader = self._get_data('test')
        self.model.eval()
        sample = self._batch(next(iter(loader)))[0]
        for _ in range(3):
            self.model(sample)
        meter = RuntimeMeter(self.model, self.device)
        sums, count = np.zeros(2, dtype=np.float64), 0
        plots = Path(self.args.test_results_dir) / setting
        plots.mkdir(parents=True, exist_ok=True)
        plot_count = getattr(self.args, 'stream_test_plot_count', 5)
        batches = set(np.linspace(0, len(loader) - 1, min(plot_count, len(loader)), dtype=int))
        for index, batch in enumerate(loader):
            x, y = self._batch(batch)
            meter.start()
            pred = self.model(x)
            meter.stop(len(x))
            pred, y = pred.cpu().numpy(), y.cpu().numpy()
            if self.args.inverse:
                pred = data.inverse_transform(pred.reshape(-1, self.args.enc_in)).reshape(pred.shape)
                y = data.inverse_transform(y.reshape(-1, self.args.enc_in)).reshape(y.shape)
            error = pred.astype(np.float64) - y.astype(np.float64)
            sums += [np.square(error).sum(), np.abs(error).sum()]
            count += y.size
            if index in batches:
                hist = x[0].cpu().numpy()
                if self.args.inverse:
                    hist = data.inverse_transform(hist)
                visual(np.r_[hist[:, -1], y[0, :, -1]], np.r_[hist[:, -1], pred[0, :, -1]],
                       str(plots / f'batch_{index}.pdf'))
                import matplotlib.pyplot as plt
                plt.close('all')
        if not count or not np.isfinite(sums).all():
            raise ValueError('Empty test set or nonfinite test metrics')
        self.test_summary = dict(setting=setting, mse=float(sums[0] / count), mae=float(sums[1] / count),
                                 metric_space='original' if self.args.inverse else 'train-standardized',
                                 batch_size=self.args.batch_size, **meter.report())
        save_json(Path(self.args.log_dir) / setting / 'test_summary.json', self.test_summary)
        print('TEST SUMMARY:', json.dumps(self.test_summary), flush=True)
        return self.test_summary
