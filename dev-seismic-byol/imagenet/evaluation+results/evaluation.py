from metrics import Metrics
from modelInfo import ModelInfo
from pathlib import Path
import os 
ROOT = Path('/petrobr/parceirosbr/spfm/joao.frare/logs+checkpoints_imagenet')
SAVE_PRETRAIN_PATH = Path('data/pretrain')
SAVE_FINETUNE_PATH = Path('data/finetune')

def build_default_metrics(root_path: Path, datasets: list[str], protocols: list[str]):
        full_dataset = ModelInfo(
        root_path= root_path,
        reduction_mode= 'full', 
        datasets= datasets,
        protocols= protocols)

        default_metrics = Metrics([full_dataset])

        configs = {
        1000: [640, 320, 160, 80, 40, 20],
        500:  [1300, 640, 320, 160, 80, 40],
        250:  [1300, 640, 320, 160, 80],
        125:  [1300, 640, 320, 160],
        }

        for num_classes, per_class_list in configs.items():
                for per_class in per_class_list:
                        model_info = ModelInfo(
                                root_path= root_path,
                                reduction_mode= 'default',  
                                num_classes= num_classes, 
                                per_class= per_class,
                                datasets= datasets,
                                protocols= protocols)
                        default_metrics += model_info
        
        return default_metrics


def build_taxonomic_metrics(root_path: Path, datasets: list[str], protocols: list[str]):
        level_to_classes = {
                9: 477,
                7: 200,
                6: 80,
                3: 9
        }

        taxonomic_experiments = []

        for level, num_classes in level_to_classes.items():
                taxonomic = ModelInfo(
                        root_path = root_path,
                        reduction_mode = 'taxonomic',
                        top_down = True,
                        level= level,
                        num_classes= num_classes,
                        datasets= datasets,
                        protocols = protocols
                )
                default = ModelInfo(
                        root_path= root_path,
                        reduction_mode= 'default',
                        num_classes= num_classes,
                        per_class= 1300,
                        datasets= datasets,
                        protocols= protocols
                )
                taxonomic_experiments.extend([taxonomic, default])
        
        return Metrics(taxonomic_experiments)


def calculate_difference_tax_x_default(modern_tax_x_default, traditional_tax_x_default):
        difference_tax_x_default = {}
        for key in traditional_tax_x_default.keys():
                if key == 'default_std' or key == 'taxonomic_std':
                        difference_tax_x_default[key] = (modern_tax_x_default[key]**2 + traditional_tax_x_default[key]**2)**(1/2)
                elif key == 'default_mean' or key == 'taxonomic_mean':
                        difference_tax_x_default[key] = modern_tax_x_default[key] - traditional_tax_x_default[key]
                else:
                        difference_tax_x_default[key] = modern_tax_x_default[key]

        return difference_tax_x_default

def calculate_difference_heatmap(mean_modern, std_modern, mean_traditional, std_traditional):
        difference_mean = mean_modern - mean_traditional
        difference_std = (std_modern**2 + std_traditional**2)**(1/2)
        return (difference_mean, difference_std)

def build_infos(versions):
        infos = {}
        for version in versions:
                infos[version] = {
                        'mean_df': None,
                        'std_df': None,
                        'tax_x_default': None
                }
        return infos

datasets = ['seam_ai_N', 'f3_N']
protocols = ['full_finetuning_deeplab', 'full_freeze_linear']
versions = ['traditional', 'modern']

scratch_baseline = ModelInfo(ROOT, scratch= True, datasets= datasets, protocols= protocols)
default_metrics = build_default_metrics(root_path= ROOT, datasets= datasets, protocols= protocols)
taxonomic_metrics = build_taxonomic_metrics(root_path= ROOT, datasets= datasets, protocols= protocols)

#-----------------------------------------------------------------------pré-treino--------------------------------------------
pretrain_infos = build_infos(versions)

PRETRAIN_SAVE = SAVE_PRETRAIN_PATH
os.makedirs(PRETRAIN_SAVE, exist_ok= True)

default_metrics.plot_baseline_relative_metric_comparison('default', True,  None, None, PRETRAIN_SAVE)
taxonomic_metrics.plot_tax_x_default_comparison('taxonomic', True,  None, None, PRETRAIN_SAVE)

#------------------------------------------------------------------finetune-------------------------------------------------------
taxonomic_metrics += scratch_baseline
default_metrics += scratch_baseline
for dataset in datasets:
        for protocol in protocols:
                FINETUNE_SAVE = SAVE_FINETUNE_PATH / dataset / protocol
                os.makedirs(FINETUNE_SAVE, exist_ok= True)
                default_metrics.plot_baseline_relative_metric_comparison('default', False,  dataset, protocol, FINETUNE_SAVE)
                taxonomic_metrics.plot_tax_x_default_comparison('taxonomic', False, dataset, protocol, FINETUNE_SAVE)

                


                

        

