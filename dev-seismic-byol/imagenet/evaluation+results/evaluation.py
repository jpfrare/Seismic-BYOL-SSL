from metrics import Metrics
from modelInfo import ModelInfo
from pathlib import Path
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
for version in versions:
        PRETRAIN_SAVE = SAVE_PRETRAIN_PATH / version 
        df_abs_mean, df_abs_std = default_metrics.build_default_dataframe(version, False, True)
        df_rel_mean, df_rel_std = default_metrics.build_default_dataframe(version, True, True)
        default_metrics.plot_baseline_relative_metric(True, version, save_path= PRETRAIN_SAVE/ 'relative.png')
        default_metrics.plot_heatmap(df_abs_mean, df_abs_std, 'absolute_metrics', PRETRAIN_SAVE)
        default_metrics.plot_heatmap(df_rel_mean, df_rel_std, 'relative_metrics', PRETRAIN_SAVE)
        




#------------------------------------------------------------------finetune-------------------------------------------------------
default_metrics += scratch_baseline
taxonomic_metrics += scratch_baseline
for dataset in datasets:
        for protocol in protocols:
                for version in versions:
                        FINETUNE_SAVE = SAVE_FINETUNE_PATH / dataset / protocol
                        df_abs_mean, df_abs_std = default_metrics.build_default_dataframe(version, False, False, dataset, protocol)
                        df_rel_mean, df_rel_std = default_metrics.build_default_dataframe(version, True, False, dataset, protocol)
                        default_metrics.plot_baseline_relative_metric(False, version, dataset, protocol, FINETUNE_SAVE / 'relative.png')
                        default_metrics.plot_heatmap(df_abs_mean, df_abs_std, 'absolute_metrics', FINETUNE_SAVE, False)
                        default_metrics.plot_heatmap(df_rel_mean, df_rel_std, 'relative_metrics', FINETUNE_SAVE, False)

                        df = df.drop(columns= ['modern mean mIoU', 'traditional mean mIoU', 'modern std mIoU', 'traditional std mIoU'], axis= 1)
                        df.to_csv(FINETUNE_SAVE / 'tax_models.txt')
                


                

        

