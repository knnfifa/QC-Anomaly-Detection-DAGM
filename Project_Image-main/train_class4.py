import torch
torch.set_float32_matmul_precision('medium')

from pathlib import Path
from anomalib.data import Folder
from anomalib.models import Patchcore
from anomalib.engine import Engine

if __name__ == '__main__':
    datamodule = Folder(
        name='dagm_class4',
        normal_dir='train/good',
        root=Path('dagm_class4'),
        abnormal_dir='test/defect',
        normal_test_dir='test/good',
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )

    model = Patchcore(
        backbone='resnet18',
        layers=['layer3'],
        coreset_sampling_ratio=0.1,
    )

    engine = Engine(
        max_epochs=1,
        accelerator='gpu',
        devices=1,
        default_root_dir='patchcore_class4',
    )

    print('Starting...')
    engine.fit(model=model, datamodule=datamodule)
    engine.test(model=model, datamodule=datamodule)
    print('Done!')
