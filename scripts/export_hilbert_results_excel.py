"""Export a timestamped, source-verified snapshot in the POEM workbook layout.

Requires openpyxl. Does not edit the reference workbook or experiment outputs.
"""
import argparse
from collections import Counter
from copy import copy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'main': ('HilbertSVDMultiscale_main', 'best_results.json'),
    'ablation': ('HilbertSVDMultiscale_ablation', 'ablation_results.json'),
    'no_history': ('HilbertSVDMultiscale_no_history', 'no_history_results.json'),
}
DATASETS = ['Weather', 'Exchange', 'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Solar',
            'NN5', 'US_Birth', 'ZafNoo', 'ECL', 'Wind', 'ILI']
VARIANTS = [(kind, gate) for gate in (True, False) for kind in ('11', '10', '01', '00', 'NH')]
LABELS = {'11': '主实验 best (11)', '10': '关闭跨尺度 (10)', '01': '关闭 SVD (01)',
          '00': '关闭两项 (00)', 'NH': '去历史输入 best'}
COLORS = {'11': 'DCE6F1', '10': 'E2EFDA', '01': 'FFF2CC', '00': 'FCE4D6', 'NH': 'E4DFEC'}
THIN = Side(style='thin', color='C6C6C6')


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def capture(root):
    sources, records = [], []
    for family, (directory, filename) in SOURCES.items():
        run = root / 'logs' / directory
        path = run / filename
        raw = path.read_bytes()
        rows = json.loads(raw)
        manifest = read(run / 'manifest.json')
        jobs = {job['setting']: job for job in manifest.get('jobs', [])}
        sources.append(dict(family=family, path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                            captured_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), rows=rows))
        for row in rows:
            setting = Path(row['checkpoint']).parent.name
            job = jobs.get(setting, {})
            config = job.get('config', {})
            trial = run / 'trials' / setting
            train = read(trial / 'training_summary.json')
            # Completion follows the captured aggregate, not a result that
            # might appear while this export is being assembled.
            tested = row.get('test_completed') is True
            test = read(trial / 'test_summary.json') if tested else {}
            if tested:
                if not test or test.get('setting') != setting:
                    raise ValueError('Completed test has no matching summary: ' + setting)
                for metric in ('mse', 'mae'):
                    if not math.isclose(row['test_' + metric], test[metric], rel_tol=1e-12, abs_tol=1e-12):
                        raise ValueError('Aggregate/test mismatch: ' + setting + ' ' + metric)
            trained = bool(row.get('train_completed', train.get('completed', False)))
            variant = '11' if family == 'main' else ('NH' if family == 'no_history' else row['ablation'])
            gate = row.get('use_gate', not row['model'].endswith('NoGate'))
            status = '测试完成' if tested else ('训练完成，待测试' if trained else '待完成')
            train_runtime = train.get('training_runtime') or {}
            record = dict(family=family, variant=variant, use_gate=gate, dataset=row['dataset'],
                seq_len=row['seq_len'], pred_len=row['pred_len'], model=row['model'], status=status,
                historical_L720=row['seq_len'] == 720, train_completed=trained, test_completed=tested,
                test_mse=row.get('test_mse') if tested else None,
                test_mae=row.get('test_mae') if tested else None,
                validation_mse=row.get('validation_mse', train.get('best_validation_loss')),
                best_epoch=row.get('best_epoch', train.get('best_epoch')),
                trained_epochs=len(train['history']) if train.get('history') else None,
                learning_rate=row['learning_rate'], d_model=row['d_model'], dropout=row['dropout'],
                phase_energy=row['phase_energy'], batch_size=row.get('batch_size', config.get('batch_size')),
                random_seed=row.get('random_seed', config.get('random_seed')),
                use_svd=row.get('use_svd', True), use_cross_scale=row.get('use_cross_scale', True),
                decoder_history=variant != 'NH',
                parameters=test.get('parameters', train.get('parameters', row.get('parameters'))),
                inference_ms_per_sample=test.get('inference_ms_per_sample') if tested else None,
                main_setting=row.get('main_setting', setting), setting=setting,
                checkpoint=row['checkpoint'], source_json=str(path),
                train_summary=str(trial / 'training_summary.json') if train else None,
                test_summary=str(trial / 'test_summary.json') if tested else None,
                full_test_mse=row.get('full_test_mse'), full_test_mae=row.get('full_test_mae'),
                mse_change_vs_full=row.get('mse_change_vs_full') if tested else None)
            if tested and record['full_test_mse']:
                record['mse_change_pct'] = 100 * (record['test_mse'] / record['full_test_mse'] - 1)
            else:
                record['mse_change_pct'] = None
            for key in ('gpu_peak_allocated_mib', 'gpu_peak_reserved_mib', 'gpu_peak_allocated_pct',
                        'gpu_device_used_peak_pct', 'gpu_memory_total_mib'):
                record['test_' + key] = test.get(key) if tested else None
                record['train_' + key] = train_runtime.get(key)
            records.append(record)
    keys = [(r['dataset'], r['seq_len'], r['pred_len'], r['variant'], r['use_gate']) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate dataset/L/H/variant/gate rows')
    return sources, records


class Exporter:
    def __init__(self, template, records):
        self.reference = load_workbook(template)
        self.wb = Workbook()
        self.wb.remove(self.wb.active)
        self.records = records
        self.lookup = {(r['dataset'], r['seq_len'], r['pred_len'], r['variant'], r['use_gate']): r for r in records}
        self.groups = [(d, 36 if d in ('NN5', 'ILI') else 96) for d in DATASETS]
        historical = {(r['dataset'], r['seq_len']) for r in records if r['seq_len'] == 720}
        self.groups += sorted(historical, key=lambda x: DATASETS.index(x[0]))
        self.expected_cells = []
        self.header_font = copy(self.reference['main_all']['C1'].font)
        self.header_font.bold = True
        self.body_font = Font(name=self.header_font.name or 'Arial', size=11, color='222222')

    def cell(self, ws, row, col, value=None, header=False, fill=None, fmt=None):
        c = ws.cell(row, col, value)
        c.font = copy(self.header_font if header else self.body_font)
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        c.border = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
        if fill:
            c.fill = PatternFill('solid', fgColor=fill)
        if fmt:
            c.number_format = fmt
        return c

    def setup(self, ws, columns):
        ws.freeze_panes = 'C3'
        ws.sheet_view.showGridLines = False
        ws.row_dimensions[1].height = 44
        ws.row_dimensions[2].height = 34
        ws.column_dimensions['A'].width = 18
        ws.column_dimensions['B'].width = 10
        for c in range(3, columns + 1):
            ws.column_dimensions[get_column_letter(c)].width = 13
        ws.print_options.horizontalCentered = True
        ws.page_setup.orientation = 'landscape'
        ws.page_setup.paperSize = ws.PAPERSIZE_A3
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.print_title_rows = '1:2'

    def comparison(self, name, variants, metrics=('test_mse', 'test_mae'), average_only=False, averages=True):
        ws = self.wb.create_sheet(name)
        width = len(metrics)
        self.setup(ws, 2 + width * len(variants))
        for row, title in ((1, 'Models'), (2, 'Metrics')):
            self.cell(ws, row, 1, title, True)
            self.cell(ws, row, 2, None, True)
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=2)
        metric_labels = {'test_mse': 'MSE', 'test_mae': 'MAE', 'parameters': 'Parameters',
                         'inference_ms_per_sample': 'Inference\nms / sample',
                         'test_gpu_peak_allocated_mib': 'GPU Peak\nAllocated MiB'}
        for v, (variant, gate) in enumerate(variants):
            start = 3 + width * v
            for c in range(start, start + width):
                self.cell(ws, 1, c, None, True, COLORS[variant])
            self.cell(ws, 1, start, LABELS[variant] + '\n' + ('带门控' if gate else '无门控'), True, COLORS[variant])
            ws.merge_cells(start_row=1, start_column=start, end_row=1, end_column=start + width - 1)
            for n, metric in enumerate(metrics):
                self.cell(ws, 2, start+n, metric_labels[metric], True, COLORS[variant])
        rownum = 3
        for dataset, length in self.groups:
            horizons = [24, 36, 48, 60] if dataset in ('NN5', 'ILI') else [96, 192, 336, 720]
            entries = ['avg'] if average_only else horizons + (['avg'] if averages else [])
            start = rownum
            for horizon in entries:
                self.cell(ws, rownum, 1, None, True, 'F2F2F2')
                self.cell(ws, rownum, 2, horizon, horizon == 'avg', 'F2F2F2' if horizon == 'avg' else None)
                ws.row_dimensions[rownum].height = 48 if average_only else 25
                for v, (variant, gate) in enumerate(variants):
                    values = [self.lookup.get((dataset, length, h, variant, gate)) for h in horizons]
                    selected = self.lookup.get((dataset, length, horizon, variant, gate)) if horizon != 'avg' else None
                    complete = all(r and r['test_completed'] for r in values)
                    for n, metric in enumerate(metrics):
                        if horizon == 'avg':
                            value = mean(r[metric] for r in values) if complete and all(r.get(metric) is not None for r in values) else '未齐4组'
                        elif selected and selected['test_completed']:
                            value = selected.get(metric)
                            if value is None:
                                value = '未记录'
                        elif selected:
                            value = selected['status']
                        else:
                            value = '—'
                        c = self.cell(ws, rownum, 3+v*width+n, value, horizon == 'avg',
                                      COLORS[variant] if horizon == 'avg' else None,
                                      '#,##0' if metric == 'parameters' else ('0.00' if 'mib' in metric else '0.000'))
                        if isinstance(value, (float, int)):
                            self.expected_cells.append((name, c.coordinate, value))
                        else:
                            c.font = Font(name=self.body_font.name, size=10, color='888888')
                        if selected:
                            c.comment = Comment(f"{selected['setting']}\n状态：{selected['status']}\n"
                                                f"验证MSE：{selected['validation_mse']}\n"
                                                f"lr={selected['learning_rate']}; d={selected['d_model']}; dropout={selected['dropout']}\n"
                                                f"来源：{selected['source_json']}", 'Experiment export')
                rownum += 1
            ws.cell(start, 1).value = dataset + f'\nL={length}' + ('\n历史保留' if length == 720 else '')
            if rownum - start > 1:
                ws.merge_cells(start_row=start, start_column=1, end_row=rownum-1, end_column=1)
        ws.print_area = f'A1:{get_column_letter(ws.max_column)}{ws.max_row}'

    def detail(self, name, columns, records):
        ws = self.wb.create_sheet(name)
        ws.freeze_panes = 'E2'
        ws.sheet_view.showGridLines = False
        for i, (key, label) in enumerate(columns, 1):
            self.cell(ws, 1, i, label, True, 'DCE6F1')
            long_fields = ('setting', 'main_setting', 'checkpoint', 'source_json', 'train_summary', 'test_summary')
            ws.column_dimensions[get_column_letter(i)].width = 55 if key in long_fields else (40 if key == 'model' else 18)
        ws.row_dimensions[1].height = 42
        for rownum, record in enumerate(records, 2):
            for col, (key, _) in enumerate(columns, 1):
                value = record.get(key)
                if isinstance(value, bool):
                    value = '是' if value else '否'
                c = self.cell(ws, rownum, col, value, fill='F5F8FC' if rownum % 2 == 0 else None)
                if isinstance(value, float):
                    c.number_format = '0.000000' if ('mse' in key or 'mae' in key or key == 'learning_rate') else '0.000'
                if isinstance(value, (int, float)):
                    self.expected_cells.append((name, c.coordinate, value))
                if key == 'mse_change_pct' and value is not None:
                    c.font = Font(name=self.body_font.name, size=11, color='008000' if value < 0 else 'C00000')
            ws.row_dimensions[rownum].height = 22
        ws.auto_filter.ref = ws.dimensions
        if records:
            table = Table(displayName='Table' + str(len(self.wb.worksheets)), ref=ws.dimensions)
            table.tableStyleInfo = TableStyleInfo(name='TableStyleMedium2', showRowStripes=True)
            ws.add_table(table)

    def build(self, sources, template, timestamp):
        self.comparison('main_all', VARIANTS)
        self.comparison('main_avg', VARIANTS, average_only=True)
        self.comparison('main_best', [('11', True), ('11', False)])
        self.comparison('ablation', [v for v in VARIANTS if v[0] != 'NH'])
        self.comparison('ablation_avg', [v for v in VARIANTS if v[0] != 'NH'], average_only=True)
        self.comparison('no_history', [v for v in VARIANTS if v[0] in ('11', 'NH')])
        self.comparison('no_history_avg', [v for v in VARIANTS if v[0] in ('11', 'NH')], average_only=True)
        self.comparison('efficiency', VARIANTS,
                        metrics=('parameters', 'inference_ms_per_sample', 'test_gpu_peak_allocated_mib'), averages=False)
        identity = [('dataset', '数据集'), ('seq_len', '回看长度 L'), ('pred_len', '预测长度 H'),
                    ('family', '实验类别'), ('variant', '版本编号'), ('use_gate', '带门控'), ('status', '完成状态')]
        perf = [('test_mse', '测试 MSE'), ('test_mae', '测试 MAE'), ('validation_mse', '最佳验证 MSE'),
                ('parameters', '模型参数量'), ('inference_ms_per_sample', '推理 ms/样本')]
        resources = [(prefix + key, stage + label) for prefix, stage in [('train_', '训练：'), ('test_', '测试：')]
                     for key, label in [('gpu_peak_allocated_mib', '进程峰值 allocated MiB'),
                                        ('gpu_peak_reserved_mib', '进程峰值 reserved MiB'),
                                        ('gpu_peak_allocated_pct', 'allocated 占总显存 %'),
                                        ('gpu_device_used_peak_pct', '采样整卡显存峰值 %'),
                                        ('gpu_memory_total_mib', 'GPU 总显存 MiB')]]
        params = [('learning_rate', '学习率'), ('d_model', '隐维 d'), ('dropout', 'Dropout'),
                  ('phase_energy', 'SVD 能量阈值'), ('batch_size', 'Batch size'), ('random_seed', 'Seed'),
                  ('best_epoch', '最佳 epoch'), ('trained_epochs', '实际训练轮数'), ('use_svd', '启用 SVD'),
                  ('use_cross_scale', '启用跨尺度'), ('decoder_history', '解码器接历史'),
                  ('model', '模型名称'), ('historical_L720', '历史 L720 结果')]
        provenance = [('setting', '任务 ID'), ('main_setting', '对应主实验 ID'), ('checkpoint', '最佳权重路径'),
                      ('source_json', '来源汇总 JSON'), ('train_summary', '训练 summary 路径'), ('test_summary', '测试 summary 路径')]
        comparisons = [('full_test_mse', '对应主实验 MSE'), ('full_test_mae', '对应主实验 MAE'),
                       ('mse_change_vs_full', 'MSE 差值'), ('mse_change_pct', 'MSE 变化 %')]
        order = sorted(self.records, key=lambda r: (r['seq_len']==720, DATASETS.index(r['dataset']), r['seq_len'],
                                                    r['pred_len'], VARIANTS.index((r['variant'],r['use_gate']))))
        self.detail('efficiency_detail', identity + perf + resources + [('batch_size', 'Batch size')], order)
        self.detail('parameter detail', identity + params + [('validation_mse', '最佳验证 MSE')] + provenance, order)
        self.detail('all_results', identity + perf + comparisons + resources + params + provenance, order)
        notes = [
            ('导出时间（北京时间）', timestamp),
            ('参考文件', str(template)),
            ('表格布局', '仿照参考文件：模型横向分组，每组 MSE/MAE；数据集按四个 H 加 avg 排列。main_all 汇总全部 10 个版本。'),
            ('best 定义', '主实验各数据集/L/H/门控版本按验证 MSE 选超参；消融及去历史版本使用继承超参训练中的最佳验证 checkpoint。没有重新按测试 MSE 挑选配置。'),
            ('版本说明', '11=完整；10=关闭跨尺度；01=关闭SVD；00=两项关闭；NH=仅删除最终MLP历史输入。带/无门控分别保留。'),
            ('当前范围', 'L=96；NN5/ILI 为 L=36。已完成的历史 L=720 主实验结果同样记录，明确标为历史保留，不与 L=96 混合。'),
            ('缺失与未完成', '— 表示快照中无记录；待完成/待测试不是0。空白资源字段表示未记录或尚未完成。'),
            ('均值口径', '同一数据集/L/模型的四个指定 H 全部测试完成才计算算术均值，否则显示未齐4组；平均保留原始精度。'),
            ('资源表', 'efficiency 横向显示参数量、测试 ms/样本、测试进程峰值 allocated MiB；efficiency_detail 同时记录训练与测试 allocated/reserved/占比。'),
            ('显存口径', 'allocated/reserved 为本进程 PyTorch 峰值；整卡显存占比含其他并行任务，不代表单模型独占占用。百分数列直接记录百分数，例如17.5代表17.5%。'),
            ('时延口径', '预热后 CUDA 同步的前向耗时除以样本数；排除数据读取、传输、指标、画图。是对应 batch_size 下摊销时延，并行竞争影响数值。'),
            ('指标口径', '本实验默认在训练集标准化空间统计 MSE/MAE；不混用原始单位。'),
            ('一致性校验', '所有标记测试完成的 MSE/MAE 均核对独立 test_summary.json；所有数值单元格在保存后回读核对。'),
            ('快照性质', '结果是各源文件读取时的快照，不自动更新。原实验继续运行；本文件没有覆盖参考表或旧结果。'),
            ('精度', '展示表显示3位小数；all_results 保留更细显示，底层存完整浮点值。无多seed统计，不生成虚构std。'),
        ]
        for family in SOURCES:
            rows = [r for r in self.records if r['family']==family]
            notes.append((family+' 数量', f"记录 {len(rows)}；测试完成 {sum(r['test_completed'] for r in rows)}；未完成 {sum(not r['test_completed'] for r in rows)}"))
        for source in sources:
            notes.extend([(source['family']+' 来源', source['path']),
                          (source['family']+' 读取时间',source['captured_at']),
                          (source['family']+' SHA256',source['sha256'])])
        self.detail('导出说明', [('key','项目'),('value','说明')], [dict(key=k,value=v) for k,v in notes])
        ws = self.wb['导出说明'];ws.column_dimensions['A'].width=30;ws.column_dimensions['B'].width=120
        ws.freeze_panes='A2'
        for row in range(2,ws.max_row+1):
            ws.row_dimensions[row].height=44
            ws.cell(row,2).alignment=Alignment(horizontal='left',vertical='center',wrap_text=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template',default=str(ROOT.parent/'副本POEM result.xlsx'))
    parser.add_argument('--output')
    args=parser.parse_args()
    timestamp=datetime.now(ZoneInfo('Asia/Shanghai'))
    output=Path(args.output) if args.output else ROOT/'exports'/f'HilbertSVD_全部实验结果_{timestamp:%Y%m%d_%H%M%S}.xlsx'
    template=Path(args.template).resolve()
    if output.resolve()==template or output.exists():
        raise FileExistsError('Choose a new output file; existing workbooks are never overwritten')
    template_hash=hashlib.sha256(template.read_bytes()).hexdigest()
    sources,records=capture(ROOT)
    exporter=Exporter(template,records)
    exporter.build(sources,template,timestamp.isoformat())
    output.parent.mkdir(parents=True,exist_ok=True)
    exporter.wb.save(output)
    check=load_workbook(output,data_only=True)
    for sheet,coordinate,expected in exporter.expected_cells:
        actual=check[sheet][coordinate].value
        if not isinstance(actual,(int,float)) or not math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12):
            raise AssertionError((sheet,coordinate,expected,actual))
    if check['all_results'].max_row!=len(records)+1:
        raise AssertionError('Incomplete export')
    if hashlib.sha256(template.read_bytes()).hexdigest()!=template_hash:
        raise AssertionError('Reference workbook changed')
    snapshot=dict(exported_at=timestamp.isoformat(),template=str(template),template_sha256=template_hash,
                  sources=sources,records=records,verified_numeric_cells=len(exporter.expected_cells))
    output.with_suffix('.snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2))
    print(json.dumps(dict(output=str(output),sheets=check.sheetnames,records=len(records),
                         tested=sum(r['test_completed'] for r in records),
                         by_family={family:dict(records=sum(r['family']==family for r in records),
                            tested=sum(r['family']==family and r['test_completed'] for r in records)) for family in SOURCES},
                         verified_numeric_cells=len(exporter.expected_cells)),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
