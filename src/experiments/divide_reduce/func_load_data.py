import os
import numpy as np
import pandas as pd


def func_load_data(filename, sheet_name=None):
    """
    读取数据 (兼容 Excel 和 CSV)

    参数:
        filename: 文件完整路径
        sheet_name: 工作表名称 (对于 CSV，此参数将被忽略)

    返回:
        raw: 字典，包含清洗后的原始数据 raw['x'], raw['y'], raw['z']
        norm: 字典，norm['data'] 是归一化后的三列矩阵
        params: 字典，包含归一化参数 params['min_val'] 和 params['range_val']
    """
    # 1. 识别文件类型
    _, ext = os.path.splitext(filename)
    ext = ext.lower()
    is_csv = (ext == '.csv')

    raw_matrix = None  # 初始化

    # 2. 读取数据
    try:
        if is_csv:
            print(f'  > 正在读取 CSV 文件 (忽略 Sheet 参数) ...')
            # 注意这里加了 sep=r'\s+'，并且用 to_numeric 防止文字报错
            df = pd.read_csv(filename, header=None, sep=r'\s+')
            raw_matrix = df.apply(pd.to_numeric, errors='coerce').values.astype(float)
        else:
            print(f'  > 正在读取 Excel Sheet: [{sheet_name}] ...')
            # Excel 读取不需要 sep，删掉它
            df = pd.read_excel(filename, sheet_name=sheet_name, header=None)
            raw_matrix = df.values.astype(float)

        rows, cols = raw_matrix.shape
        print(f'    原始读取尺寸: {rows} 行 x {cols} 列')

        # 3. 检查列数与容错处理
        if cols < 3:
            print(f'    [警告] 仅识别到 {cols} 列数值数据。')
            if rows > 0:
                print('前 5 行预览:')
                print(raw_matrix[:min(5, rows), :])
            raise ValueError('数据列数不足 (少于 3 列)！请检查文件内容是否包含至少 3 列数值 (X, Y, Z)。')

        # 提取前三列
        x = raw_matrix[:, 0]
        y = raw_matrix[:, 1]
        z = raw_matrix[:, 2]

    except Exception as e:
        raise RuntimeError(f'读取文件失败: {str(e)}')

    # 4. 数据清洗 (去除 NaN)
    # 找出 x,y,z 同时不是 NaN 的行
    valid_idx = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(z)

    x_clean = x[valid_idx]
    y_clean = y[valid_idx]
    z_clean = z[valid_idx]

    removed_count = np.sum(~valid_idx)
    print(f'    清洗后有效数据点: {len(x_clean)} 个 (去除了 {removed_count} 个无效行)')

    if len(x_clean) == 0:
        raise ValueError('清洗后数据为空！请检查文件是否全为文字或非数值格式。')

    # 封装输出
    raw = {'x': x_clean, 'y': y_clean, 'z': z_clean}

    clean_data = np.column_stack([x_clean, y_clean, z_clean])

    # 5. 归一化 (Min-Max)
    min_val = np.min(clean_data, axis=0)
    max_val = np.max(clean_data, axis=0)
    range_val = max_val - min_val

    # 防止除以 0 (如果某列数据全是同一个值)
    range_val[range_val == 0] = 1.0

    data_norm = (clean_data - min_val) / range_val

    norm = {'data': data_norm}
    params = {'min_val': min_val, 'range_val': range_val}

    print(f'  > 归一化完成。范围: [{min_val.min():f}, {max_val.max():f}]')

    return raw, norm, params
