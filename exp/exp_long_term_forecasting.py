from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import json
import math
import time
import warnings
import numpy as np
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        optimizer = optim.Adam
        model_optim = optimizer(self.model.parameters(), lr=self.args.learning_rate,
                               weight_decay=getattr(self.args, 'weight_decay', 0.0))
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def _initialize_phase_basis(self, train_data):
        """Calibrate HilbertSVD once, using only historical training windows.

        Initialize the original module before its first parallel forward so
        every replica uses the same U/r. Validation/test never call this.
        """
        if self.args.model not in ('HilbertSVDDirect', 'HilbertSVDDirectNoGate', 'HilbertSVDDirectFixedGate', 'HilbertSVDDirectLearnable'):
            return
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if model.rank:
            return
        window_count = len(train_data)
        if window_count < 1:
            raise ValueError('No training windows available for HilbertSVD initialization')
        if self.args.model in ('HilbertSVDDirect', 'HilbertSVDDirectNoGate', 'HilbertSVDDirectFixedGate', 'HilbertSVDDirectLearnable'):
            batch_size = getattr(self.args, 'phase_init_batch_size', 64)
            if batch_size < 1:
                raise ValueError('phase_init_batch_size must be positive')

            def all_training_histories():
                # Iterate dataset indices directly: no sampling, no shuffle,
                # no drop_last, and no target/validation/test values are used.
                for start in range(0, window_count, batch_size):
                    yield torch.stack([
                        torch.as_tensor(train_data[index][0], dtype=torch.float32)
                        for index in range(start, min(start + batch_size, window_count))
                    ])

            print('HilbertSVD basis: calibrating ALL {} training windows (batch_size={})'.format(
                window_count, batch_size), flush=True)
            model.initialize_basis_from_batches(all_training_histories())
            print('HilbertSVD basis: all_windows={}, rank={}/{}, centered_energy={:.4f} (target={:.4f})'.format(
                model.basis_window_count.item(), model.rank, model.enc_in,
                model.captured_energy.item(), model.energy_threshold), flush=True)
            return

    def vali(self, vali_data, vali_loader, criterion):
        total_loss, total_elements = 0.0, 0
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach()
                true = batch_y.detach()

                loss = criterion(pred, true)

                total_loss += loss.item() * true.numel()
                total_elements += true.numel()
        self.model.train(was_training)
        if total_elements == 0:
            raise ValueError('Validation loader is empty; check sequence/prediction lengths')
        return total_loss / total_elements

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')

        self._initialize_phase_basis(train_data)

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        history = []
        best_epoch, best_validation = 0, float('inf')
        if self.args.train_epochs < 1 or train_steps < 1:
            raise ValueError('Training requires at least one epoch and one batch')
        grad_clip = getattr(self.args, 'grad_clip', 0.0)

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(model_optim)
                        nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            if not math.isfinite(train_loss) or not math.isfinite(vali_loss):
                raise FloatingPointError('Non-finite training/validation loss')
            history.append(dict(epoch=epoch + 1, train_loss=float(train_loss),
                                validation_loss=float(vali_loss),
                                learning_rate=model_optim.param_groups[0]['lr']))
            selection_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
            if hasattr(selection_model, 'selection_statistics'):
                history[-1]['spectral_selection'] = selection_model.selection_statistics()
            if vali_loss <= best_validation:
                best_epoch, best_validation = epoch + 1, float(vali_loss)
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss))
            early_stopping(vali_loss, self.model, path)
            self.training_summary = dict(
                setting=setting, best_epoch=best_epoch, best_validation_loss=best_validation,
                epochs_completed=epoch + 1, early_stopped=early_stopping.early_stop,
                selection_metric='validation MSE (element-weighted)', history=history,
                parameters=sum(p.numel() for p in self.model.parameters()),
                args=vars(self.args), checkpoint=os.path.join(path, 'checkpoint.pth'))
            summary_path = os.path.join(path, 'training_summary.json')
            with open(summary_path + '.tmp', 'w', encoding='utf-8') as handle:
                json.dump(self.training_summary, handle, indent=2, default=str)
            os.replace(summary_path + '.tmp', summary_path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))

        selection_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if hasattr(selection_model, 'selection_statistics'):
            self.training_summary['best_spectral_selection'] = selection_model.selection_statistics()
            with open(summary_path + '.tmp', 'w', encoding='utf-8') as handle:
                json.dump(self.training_summary, handle, indent=2, default=str)
            os.replace(summary_path + '.tmp', summary_path)
            print('Learned spectral selection:', self.training_summary['best_spectral_selection'], flush=True)

        return self.model

    def test(self, setting, test=0):
        metrics_only = getattr(self.args, 'metrics_only', False)
        if metrics_only and self.args.use_dtw:
            raise ValueError('--metrics_only cannot be combined with --use_dtw')
        metric_sums = np.zeros(4, dtype=np.float64)
        metric_count = 0
        test_data, test_loader = self._get_data(flag='test')
        plot_count = getattr(self.args, 'stream_test_plot_count', 0)
        if plot_count < 0:
            raise ValueError('stream_test_plot_count must be nonnegative')
        plot_batches = set(np.linspace(0, len(test_loader) - 1,
                                       min(plot_count, len(test_loader)), dtype=int))
        if test:
            print('loading model')
            checkpoint_path = os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))

        preds = []
        trues = []
        folder_path = os.path.join(getattr(self.args, 'test_results_dir', './test_results'), setting, '')
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                if metrics_only:
                    # Element weighting includes the final, possibly smaller batch.
                    error = true.astype(np.float64) - pred.astype(np.float64)
                    with np.errstate(divide='ignore', invalid='ignore'):
                        relative = error / true
                        metric_sums += [np.abs(error).sum(), np.square(error).sum(),
                                        np.abs(relative).sum(), np.square(relative).sum()]
                    metric_count += true.size
                else:
                    preds.append(pred)
                    trues.append(true)
                if (metrics_only and i in plot_batches) or (not metrics_only and i % 20 == 0):
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))
                    import matplotlib.pyplot as plt
                    plt.close()

        if metrics_only:
            if not metric_count:
                raise ValueError('Test loader is empty')
            mae, mse, mape, mspe = metric_sums / metric_count
            if not np.isfinite([mae, mse]).all():
                raise FloatingPointError('Non-finite test MAE/MSE')
            values = np.array([mae, mse, np.sqrt(mse), mape, mspe])
            folder = os.path.join(getattr(self.args, 'results_dir', './results'), setting)
            os.makedirs(folder, exist_ok=True)
            np.save(os.path.join(folder, 'metrics.npy'), values)
            print('mse:{}, mae:{} (streamed, {} elements)'.format(mse, mae, metric_count))
            return

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = os.path.join(getattr(self.args, 'results_dir', './results'), setting, '')
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        return
