"""Published split fingerprints and training recipes."""
import numpy as np

MODALITIES = ('T1', 'T1+C', 'T2')
FEATURES = ('fine', 'middle', 'deep', 'penultimate', 'terminal')
ROI = np.array([192, 192, 32])
MARS_SHA = '88388a59d92935a15d30bd41c0e9dbece99ba78db73cb374d44290fd6566ccc3'
MANIFEST_SHA = {
    'gcnc': '427afdbf25a0d193c129e029d771d2ad042876de4951c68041956be08482cdf8',
    'foshan': '768aa437349012d7428698f836db32f0cc0465199e7061c93a1179f67206f6b8',
}
GCNC_FINGERPRINT = '4c27b03e530606f798c191fefc5218959a80c3025eac506acaa5a9ad1281f2c9'
COUNTS = {'gcnc': (636, 269, 166), 'foshan': (194, 28, 55)}
ARM = 'coupled_state'
TRAIN = {
    'gcnc': dict(epochs=24, validation_interval=4, lr=.001, min_lr=.00015, weight_decay=.001),
    'foshan': dict(epochs=80, validation_interval=8, lr=.0007, min_lr=.000084,
                   weight_decay=.001, ema=.98, window_probabilities=(.2125, .2125, .2125, .2125, .15)),
}
