"""日志工具：将控制台输出（stdout/stderr）同步写入 log 目录下的日志文件。

用法：
    from src.utils.logger import setup_logging
    log_path = setup_logging('train', suffix='full')

之后所有 print() 输出以及 tqdm 进度条、错误堆栈都会同时显示在控制台
并写入日志文件，日志文件位于 config.log_dir 下，文件名带时间戳。
"""

import os
import sys
import atexit
from datetime import datetime


class _Tee:
    """同时写入多个流的流包装器（用于 stdout/stderr 重定向）。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self):
        # 委托给底层真实流，tqdm 会据此决定是否绘制进度条
        for s in self.streams:
            if hasattr(s, 'isatty'):
                return s.isatty()
        return False

    def __getattr__(self, name):
        # 委托 encoding / errors / newlines 等属性到第一个拥有该属性的流
        for s in self.streams:
            if hasattr(s, name):
                return getattr(s, name)
        raise AttributeError(name)


class _ProgressFilterStream:
    """文件流包装器：过滤基于 \\r 的进度条更新（如 tqdm），避免日志文件被刷屏。

    模拟终端行为：以 \\r 分隔的覆盖行只保留最后一段；只有以 \\n 结束的完整行
    才写入文件。这样 tqdm 进度条在文件中只会留下「最终状态」一行，而真实的
    错误堆栈（以 \\n 分行）能完整保留。
    """

    def __init__(self, file_obj):
        self._f = file_obj
        self._line_buf = ""

    def write(self, data):
        if not data:
            return
        self._line_buf += data
        # 模拟回车覆盖：只保留最后一次 \\r 之后的内容
        if '\r' in self._line_buf:
            self._line_buf = self._line_buf.rsplit('\r', 1)[-1]
        # 把已完成的行（以 \n 结尾）写入文件，剩余部分留在缓冲区
        if '\n' in self._line_buf:
            idx = self._line_buf.rfind('\n')
            self._f.write(self._line_buf[:idx + 1])
            self._line_buf = self._line_buf[idx + 1:]

    def flush(self):
        if self._line_buf:
            self._f.write(self._line_buf)
            self._line_buf = ""
        try:
            self._f.flush()
        except Exception:
            pass

    def close(self):
        self.flush()
        try:
            self._f.close()
        except Exception:
            pass

    def isatty(self):
        return False


def setup_logging(script_name, log_dir=None, suffix=None, capture_stderr=True):
    """安装 stdout/stderr 重定向，使控制台输出同时写入日志文件。

    参数:
        script_name: 脚本名称，用于日志文件命名（如 'train', 'demo', 'ablation'）
        log_dir: 日志目录，默认使用 config.log_dir
        suffix: 文件名后缀（如消融变体名 'no_fft'），可选
        capture_stderr: 是否同时捕获 stderr（默认 True）

    返回:
        log_path: 日志文件绝对路径
    """
    if log_dir is None:
        try:
            from src.config import config
            log_dir = config.log_dir
        except Exception:
            log_dir = "log"

    os.makedirs(log_dir, exist_ok=True)

    # 生成带时间戳的日志文件名：{script}[_{suffix}]_{YYYYMMDD_HHMMSS}.txt
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    parts = [script_name]
    if suffix:
        parts.append(str(suffix))
    parts.append(timestamp)
    log_path = os.path.abspath(os.path.join(log_dir, '_'.join(parts) + '.txt'))

    log_file = open(log_path, 'w', encoding='utf-8', buffering=1)

    # stdout：控制台 + 文件（直接透传）
    sys.stdout = _Tee(sys.__stdout__, log_file)

    # stderr：控制台 + 过滤后的文件（过滤 tqdm 进度条）
    if capture_stderr:
        sys.stderr = _Tee(sys.__stderr__, _ProgressFilterStream(log_file))

    # 程序退出时刷新缓冲并关闭日志文件
    def _cleanup():
        try:
            sys.stdout.flush()
        except Exception:
            pass
        try:
            sys.stderr.flush()
        except Exception:
            pass
        try:
            log_file.flush()
            log_file.close()
        except Exception:
            pass

    atexit.register(_cleanup)

    # 写入日志头
    print(f"[日志] 已启用日志记录: {log_path}")
    print(f"[日志] 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[日志] 运行命令: {' '.join(sys.argv)}")
    print('-' * 60)

    return log_path
