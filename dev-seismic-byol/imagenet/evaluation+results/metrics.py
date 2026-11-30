import pandas as pd
import os
import matplotlib.pyplot as plt
import math
from pathlib import Path
import yaml
import numpy as np
import copy
from modelInfo import ModelInfo
import seaborn as sns
from collections import defaultdict

class Metrics():
    models: list[ModelInfo]

    def __init__(self, models: list[ModelInfo]):
        self.models = models
    
    def __add__(self, other):
        if isinstance(other, Metrics):
            return Metrics(self.models + other.models)
        elif isinstance(other, ModelInfo):
            self.models.append(other)
            return self
        return NotImplemented
    
    def _save_plot(self, fig, filename: str, save_path: Path):
        save_path.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            save_path / filename,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)
    
    def individual_plot(
        self,
        version: str,
        title: str,
        save_path: Path,
        y1_axis: list[str],
        y2_axis: list[str] | None,
        y2_limits: tuple[float, float] | None,
        x_axis: str,
        mul_factor1: float = 1,
        mul_factor2: float = 1,
        ncols: int = 4,
        y1scale: str | None = None,
        y2scale: str | None = None,
        finetune: bool = False,
        dataset: str | None = None,
        protocol: str | None = None):

        '''plota vários gráficos (cada um referente a um modelo) de um conjunto de métricas escolhido (média sombreado com desvio padrão)'''

        num_models = len(self.models)
        nrows = math.ceil(num_models/ncols) #dado um número de colunas, consegue calcular o número de linhas

        fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 8), sharey= True) #fig -> contém a painel que contém os demais gráficos, axs é a lista de mini gráficos

        axs = axs.flatten() if num_models > 1 else [axs]

        handles = []
        labels = []

        for i in range(num_models):
            ax = axs[i]
            dataframe = self.models[i].get_pretrain_dataframe(version) if not finetune else self.models[i].get_finetune_dataframe(version,dataset, protocol)
            if dataframe.empty:
                continue

            for metric in y1_axis:
                mean = dataframe[f'mean_{metric}']*mul_factor1
                std = dataframe[f'std_{metric}']*mul_factor1

                ax.plot(
                    dataframe[x_axis],
                    mean,
                    linewidth= 2,
                    label= metric
                )

                ax.fill_between(
                    dataframe[x_axis],
                    mean - std,
                    mean + std,
                    alpha= 0.15,
                    zorder= 2
                )
            ax.set_title(self.models[i].model_name, fontsize=12, fontweight='bold')
            ax.grid(True, linestyle='--', alpha=0.5)

            if y1scale is not None:
                ax.set_yscale(y1scale)

            if i == 0:
                handle, label = ax.get_legend_handles_labels()
                handles.extend(handle)
                labels.extend(label)

            if y2_axis is not None:
                ax2 = ax.twinx()

                for metric in y2_axis:
                    mean = dataframe[f'mean_{metric}'] * mul_factor2
                    std = dataframe[f'std_{metric}'] * mul_factor2

                    ax2.plot(
                        dataframe[x_axis],
                        mean,
                        linewidth = 1.2,
                        label = metric,
                        color= 'green',
                        alpha= 0.5
                    )

                    ax2.fill_between(
                        dataframe[x_axis],
                        mean - std,
                        mean + std,
                        alpha= 0.15,
                        zorder= 2,
                        color= 'green'
                    )

                if y2scale is not None:
                    ax2.set_yscale(y2scale)

                ax2.set_ylim(y2_limits)

                if i == 0:
                    handle, label = ax2.get_legend_handles_labels()
                    handles.extend(handle)
                    labels.extend(label)
            

        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
            bbox_to_anchor=(0.5, 0.98),
            frameon=False,
            fontsize=12
        )

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        #apaga os quadradinhos não preenchidos
        for i in range(num_models, len(axs)):
            fig.delaxes(axs[i])

        self._save_plot(fig, f'{title}.png', save_path)
    
    def group_plot(
        self,
        version: str,
        title: str,
        save_path: Path,
        x_axis: str,
        x_axis_label: str,
        y_axis: str,
        y_axis_label: str,
        min_y: float | None = None,
        max_y: float | None = None,
        y_step: float | None = None,
        mul_factor: float = 1,
        yscale: str | None =  None,
        finetune: bool = False,
        dataset: str | None = None,
        protocol: str | None = None):

        '''plot de apenas um gráfico da única variável escolhida para todos os modelos (média sombreado com desvio padrão)
        mul_factor é o fator multiplicativo para a variável y'''

        plt.figure(figsize=(16,6))

        for model in self.models:
            dataframe = model.get_pretrain_dataframe(version) if not finetune else model.get_finetune_dataframe(version,dataset, protocol)
            if dataframe.empty:
                continue

            mean = dataframe[f'mean_{y_axis}']*mul_factor
            std = dataframe[f'std_{y_axis}']*mul_factor

            plt.plot(
                dataframe[x_axis],
                mean,
                linewidth= 2,
                label= model.model_name
            )

            plt.fill_between(
                dataframe[x_axis],
                mean - std,
                mean + std,
                alpha = 0.15,
                zorder = 2
            )
        
            plt.xlabel(x_axis_label, fontsize= 12)
            plt.ylabel(y_axis_label, fontsize= 12)

        if yscale is not None:
            plt.yscale(yscale)
            
        if min_y is not None and max_y is not None:
            plt.ylim(min_y, max_y)

        if y_step is not None:
            if min_y is None or max_y is None:
                ymin, ymax = plt.ylim()
                ticks = np.arange(ymin, ymax + y_step, y_step)
            else:
                ticks = np.arange(min_y, max_y + y_step, y_step)
            
            plt.yticks(ticks)
        
        plt.legend(
            loc='best',      # ou 'upper right', 'lower left', etc.
            fontsize=10,
            frameon=True,
            ncol=2           # opcional, divide em 2 colunas se houver muitos modelos
        )
        save_path.mkdir(parents=True, exist_ok=True)
        save_path = save_path / f'{title}.png'
        plt.savefig(save_path, dpi= 300, bbox_inches='tight')
        plt.close()

    def build_default_dataframe(
        self, 
        version: str, 
        relative: bool,
        pretrain: bool = True, 
        dataset: str | None = None, 
        protocol: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        '''monta o heatmap para os experimentos default'''

        if relative:
            baseline = next(model for model in self.models if model.model_name == 'full')

        if pretrain:
            models = [model for model in self.models if not (model.scratch)]
        else:
            models = [model for model in self.models]

        rows = sorted({model.pretrained_classes for model in models}, reverse= True)
        cols = sorted({model.pretrained_images for model in models})

        df_mean = pd.DataFrame(np.nan, index= rows, columns= cols)
        df_std = pd.DataFrame(np.nan, index= rows, columns= cols)

        for model in self.models:
            if pretrain:
                mean, std = model.get_pretrain_top1acc(version)

                if relative:
                    difference = model.get_pretrain_repetition_top1acc() - baseline.get_pretrain_repetition_top1acc()
                    mean, std = np.mean(difference), np.std(difference, ddof= 1)

            else:

                if relative:
                    difference = model.get_finetune_repetition_miou(version, dataset, protocol)
                    mean, std = np.mean(difference), np.mean(std, ddof= 1)

                mean, std = model.get_finetune_miou(version, dataset, protocol)
                
            mean*= 100
            std*= 100
            
            df_mean.loc[model.pretrained_classes, model.pretrained_images] = mean
            df_std.loc[model.pretrained_classes, model.pretrained_images] = std

        return (df_mean, df_std)
    
    def plot_heatmap(
    self,
    df_mean: pd.DataFrame,
    df_std: pd.DataFrame,
    title: str,
    save_path: Path,
    pretrain: bool = False,
    cmap: str = "rocket",
    difference: bool = False
    ):  

        if difference and not pretrain:
            df_mean = df_mean.drop(index= 0, columns= 0)
            df_std = df_std.drop(index= 0, columns= 0)

        rows = list(df_mean.index)
        cols = list(df_mean.columns)
        
        fig, ax = plt.subplots(figsize=(8, 6))

        df_annot = df_mean.copy().astype(object)
        for i in range(len(rows)):
            for j in range(len(cols)):
                mean = df_mean.iloc[i,j]
                std = df_std.iloc[i,j]

                if not np.isnan(mean):
                    df_annot.iloc[i,j] = f'{mean:.2f}%\n±{std:.2f}%' if not difference else f'{mean:.2f}%'
                else:
                    df_annot.iloc[i,j] = ''
        
        def format_number(n):
            if n >= 1_000_000:
                return f"{n / 1_000_000:.2f}M"
            elif n >= 1_000:
                return f"{n / 1_000:.0f}k"
            return str(n)
        
        x_labels = [format_number(n) for n in cols]

        sns.heatmap(
            data= df_mean,
            cmap= cmap,
            annot= df_annot,
            xticklabels= x_labels,
            ax= ax,
            linecolor= 'white',
            cbar_kws = {
                'label': 'Top-1 Accuracy (%)' if pretrain else 'mIoU (%)'
            },
            fmt= ''
        )

        ax.set(xlabel= 'Number of Pretrained Images', ylabel= 'Number of Pretrained Classes')
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()

        
        fig.tight_layout()
        self._save_plot(
            fig,
            f"{title}.png",
            save_path,
        )
    
    def get_miou_df(self, dataset: str = None, protocol: str = None, pretrain: bool = True) -> pd.DataFrame:
        '''Recupera os dados processados de mIoU, organiza em uma tabela
        e salva em um arquivo de texto alinhado na pasta root.
        '''
        df_dict = defaultdict(list)
        for model in self.models:
            df_dict['model_name'].append(model.model_name)


            for version in model.versions:
                    if pretrain:
                        mean, std = model.get_pretrain_top1acc(version)
                        df_dict[f'{version} mean acc1'].append(mean)
                        df_dict[f'{version} std acc1'].append(std)

                    else:
                        mean, std = model.get_finetune_miou(version, dataset, protocol)
                        df_dict[f'{version} mean mIoU'].append(mean)
                        df_dict[f'{version} std mIoU'].append(std)

        print(df_dict.keys())
        return pd.DataFrame(df_dict)

    def get_tax_x_default(self, version: str, dataset: str| None, protocol: str | None, pretrain: bool) -> dict:
        '''retorna um dicionário contendo a média e desvio padrão para a configuração taxonomica, default e scratch respectiva
        o valor no indice i se refere ao número de classes contido em labels[i]'''

        classes = sorted({model.pretrained_classes for model in self.models})
        default_mean, default_std = [], []
        tax_mean, tax_std = [], []
        labels = []

        for c in classes:

            default_model = next(
                (
                    m for m in self.models
                    if m.reduction_mode == "default"
                    and m.pretrained_classes == c
                ),
                None,
            )

            tax_model = next(
                (
                    m for m in self.models
                    if m.reduction_mode == "taxonomic"
                    and m.pretrained_classes == c
                ),
                None,
            )

            if default_model is None or tax_model is None:
                continue

            mean, std = (
                default_model.get_pretrain_top1acc(version)
                if pretrain
                else default_model.get_finetune_miou(version, dataset, protocol)
            )

            default_mean.append(mean * 100)
            default_std.append(std * 100)

            mean, std = (
                tax_model.get_pretrain_top1acc(version)
                if pretrain
                else tax_model.get_finetune_miou(version, dataset, protocol)
            )

            tax_mean.append(mean * 100)
            tax_std.append(std * 100)

            labels.append(str(c))

            ans = {'default_mean': np.array(default_mean),
                   'default_std': np.array(default_std),
                   'taxonomic_mean':  np.array(tax_mean), 
                   'taxonomic_std': np.array(tax_std), 
                   'labels': np.array(labels)}

            if not pretrain:
                scratch_model= next((model for model in self.models if model.scratch), None)
                mean_scratch, _ = scratch_model.get_finetune_miou(version, dataset, protocol)
                ans['scratch'] = mean_scratch

        return ans
        
    def plot_taxonomic_x_default(
    self,
    title: str,
    save_path: Path,
    tax_x_default: dict,
    pretrain: bool,
    difference: bool
    ):

        x = np.arange(len(tax_x_default['labels']))
        width = 0.35
        fig, ax = plt.subplots(figsize=(9,5))

        if not pretrain:
            mean = tax_x_default['scratch']
            ax.axhline(mean*100, color= 'black', linestyle= '--', linewidth= 1.0, label= 'Scratch Baseline')

        error_style = dict(
            lw=1,
            capsize=4,
            capthick=1,
            ecolor="black"
        )

        bars_default = ax.bar(
            x - width/2,
            tax_x_default['default_mean'],
            width,
            yerr=tax_x_default['default_std'] if not difference else None,
            color="#4C72B0",
            label="Default",
            error_kw=error_style,
        )

        bars_tax = ax.bar(
            x + width/2,
            tax_x_default['taxonomic_mean'],
            width,
            yerr=tax_x_default['taxonomic_std'] if not difference else None,
            color="#D67137",
            label="Taxonomic",
            error_kw=error_style,
        )

        if difference:
            ax.set_ylim(-50, 50)
        else:
            ax.set_ylim(0, 100)

        ax.set_xticks(x)
        ax.set_xticklabels(tax_x_default['labels'], fontsize=12)

        ax.set_xlabel(
            "Number of Pretraining Classes",
            fontsize=14,
        )

        ax.set_ylabel(
            "Top-1 Accuracy (%)" if pretrain else "mIoU (%)",
            fontsize=14,
        )

        ax.tick_params(axis="y", labelsize=12)

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.25,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.legend(
            frameon=False,
            fontsize=12,
            loc="best",
        )

        plt.tight_layout()
        self._save_plot(
            fig,
            f"{title}.png",
            save_path,
        )

    def plot_baseline_relative_metric(self, pretrain: bool, version: str, dataset: str | None, protocol: str | None, save_path: Path, num_classes_used = [1000, 500, 250, 125]):
        baseline = next(
        model for model in self.models
        if model.reduction_mode == 'full'
    )

        baseline_repetitions = baseline.get_pretrain_repetition_top1acc(version)

        fig, ax = plt.subplots(figsize=(9, 5))

        for num_classes in num_classes_used:

            # Seleciona apenas experimentos default dessa quantidade de classes
            models = [
                model for model in self.models
                if model.reduction_mode == 'default'
                and model.pretrained_classes == num_classes
            ]

            # Ordena pelo número REAL de imagens
            models.sort(key=lambda model: model.pretrained_images)

            if not models:
                continue

            x = []
            means = []
            stds = []
            raw_accs = []

            for model in models:
                repetitions = model.get_pretrain_repetition_top1acc(version) if pretrain else model.get_finetune_repetition_miou(version, dataset, protocol)

                # Diferença pareada em relação ao baseline
                differences = repetitions - baseline_repetitions

                x.append(model.pretrained_images)
                means.append(np.mean(differences))
                stds.append(np.std(differences, ddof=1))

                # Acurácia absoluta para o rótulo do último ponto
                raw_accs.append(np.mean(repetitions))

            x = np.array(x)
            means = np.array(means)
            stds = np.array(stds)

            ax.errorbar(
                x,
                means,
                yerr=stds,
                marker='o',
                capsize=3,
                linewidth=1.8,
                label=f'{num_classes} classes'
            )

            # Rótulo da acurácia absoluta no último ponto
            ax.annotate(
                f'{raw_accs[-1]:.2f}%',
                (x[-1], means[-1]),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=8
            )

        if not pretrain:
            scratch = next(model for model in self.models if model.model_name == 'Scratch')
            miou_repetitions = scratch.get_finetune_repetition_miou(version, dataset, protocol)
            differences = miou_repetitions - baseline_repetitions

            mean = np.mean(differences)
            ax.axhline(mean, color= 'black', linestyle= '--', linewidth= 1.5, label='Scratch')

        ax.set_xlabel('Number of Pretrained Images')
        ax.set_ylabel('Top-1 Accuracy Diff (pp)') if pretrain else ax.set_ylabel('mIoU Diff (pp)')
        ax.set_title(f'{version.capitalize()} Pre-training')
        ax.legend(title='Number of Classes')

        ax.set_xscale('log')
        ax.set_xticks([20_000, 40_000, 80_000, 160_000,
                    320_000, 640_000, 1_280_000])
        ax.set_xticklabels(['20k', '40k', '80k', '160k',
                            '320k', '640k', '1.28M'])

        ax.grid(alpha=0.25)

        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        


