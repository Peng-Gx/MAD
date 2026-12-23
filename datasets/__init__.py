from .kitti_dataset_1215 import KITTIDataset
from .sceneflow_dataset import SceneFlowDataset
from .eth3d_dataset import ETH3DDataset
from .middlebury_dataset import MiddleburyDataset
from .booster_dataset import BoosterDataset
from .kitti_raw_dataset import KITTIrawDataset
from .drivingstereo_dataset import DrivingStereoDataset
from .sceneflow_dual_dataset import SceneFlowDualDataset
from .kitti_dataset_1215_lr import KITTIDatasetLR
from .eth3d_kitti_dataset import ETH3DKITTIDataset
from .eth3d_test_dataset import ETH3DTestDataset
from .cityscapes_dataset import CityscapesDataset
from .eth3d_kitti_dataset_aug import ETH3DKITTIAUGDataset
from .middlebury_dataset_aug import MiddleburyAUGDataset
from .kitti_dataset_1215_aug import KITTIAUGDataset
from .middlebury_dataset_aug_ln import MiddleburyAUGLNDataset

__datasets__ = {
    "sceneflow": SceneFlowDataset,
    "kitti": KITTIDataset,
    "kitti_aug":KITTIAUGDataset,
    "eth3d": ETH3DDataset,
    "eth3d_test": ETH3DTestDataset,
    "middlebury": MiddleburyDataset,
    "booster": BoosterDataset,
    "kitti_raw": KITTIrawDataset,
    "drivingstereo": DrivingStereoDataset,
    "sceneflow_dual": SceneFlowDualDataset,
    "kitti_lr": KITTIDatasetLR,
    "eth3d_kitti":ETH3DKITTIDataset,
    "eth3d_kitti_aug":ETH3DKITTIAUGDataset,
    "cityscapes": CityscapesDataset,
    "middlebury_aug": MiddleburyAUGDataset,
    "middlebury_aug_ln":MiddleburyAUGLNDataset
}
