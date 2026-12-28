import os

# 要在导入 numpy 之前设置。句子很短，多线程互相抢，反而慢好几倍
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
