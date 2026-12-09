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
from matplotlib.lines import Line2D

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
            baseline = next(iter([model for model in self.models if model.reduction_mode == 'full']))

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
                    difference = model.get_pretrain_repetition_top1acc(version) - baseline.get_pretrain_repetition_top1acc(version)
                    mean, std = np.mean(difference), np.std(difference, ddof= 1)

            else:

                if relative:
                    difference = model.get_finetune_repetition_miou(version, dataset, protocol) - baseline.get_finetune_repetition_miou(version, dataset, protocol)
                    mean, std = np.mean(difference), np.std(difference, ddof= 1)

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

    def get_tax_x_default(self, version: str, dataset: str | None, protocol: str | None, pretrain: bool) -> dict:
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

        ans = {
            'default_mean': np.array(default_mean),
            'default_std': np.array(default_std),
            'taxonomic_mean': np.array(tax_mean),
            'taxonomic_std': np.array(tax_std),
            'labels': np.array(labels),
        }

        if not pretrain:
            scratch_model = next((model for model in self.models if model.scratch), None)
            if scratch_model is not None:
                mean_scratch, _ = scratch_model.get_finetune_miou(version, dataset, protocol)
                ans['scratch'] = mean_scratch * 100 if mean_scratch <= 1.0 else mean_scratch

        return ans


    def plot_tax_x_default_comparison(
    self,
    filename: str,
    pretrain: bool,
    dataset: str | None,
    protocol: str | None,
    save_path: Path | None = None,
    versions: tuple[str, str] = ('modern', 'traditional'),  # Modern à esquerda, Traditional à direita
    ylim: tuple[float, float] | None = None,
    ):
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 6,
            "axes.titlesize": 6,
            "axes.labelsize": 6,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 5.5,
            "legend.title_fontsize": 5.5,
        })

        single_width_pt = 180
        width_in = (single_width_pt * 2) / 72.0
        height_in = (single_width_pt / 72.0) * 0.85

        # 1. Coleta os dados das duas versões via get_tax_x_default
        payloads = {
            ver: self.get_tax_x_default(ver, dataset, protocol, pretrain)
            for ver in versions
        }

        # Verifica se há valor de scratch e se é igual nos dois subplots
        scratch_vals = [
            payloads[ver]['scratch']
            for ver in versions
            if not pretrain and 'scratch' in payloads[ver]
        ]
        shared_scratch = (
            scratch_vals[0]
            if len(scratch_vals) == len(versions) and np.allclose(scratch_vals, scratch_vals[0])
            else None
        )

        # Calcula o ylim global compartilhado
        if ylim is not None:
            final_ylim = ylim
        else:
            all_highs = []
            all_lows = []
            for data in payloads.values():
                all_highs.extend(data['default_mean'] + data['default_std'])
                all_highs.extend(data['taxonomic_mean'] + data['taxonomic_std'])
                all_lows.extend(data['default_mean'] - data['default_std'])
                all_lows.extend(data['taxonomic_mean'] - data['taxonomic_std'])
                if not pretrain and 'scratch' in data:
                    all_lows.append(data['scratch'])

            ymin = min(0.0, min(all_lows) * 0.9)
            ymax = max(all_highs) * 1.12
            final_ylim = (ymin, ymax)

        # 2. Cria figura 1x2 com eixo Y compartilhado
        fig, axes = plt.subplots(
            1, 2,
            figsize=(width_in, height_in),
            sharey=True,
            gridspec_kw={'wspace': 0.06}
        )

        color_default = "#BE3DEC"  # Azul royal intenso
        color_tax = "#DE733A"      # Laranja queimado vibrante
        bar_width = 0.34

        # 3. Plota cada subplot (sem título)
        for ax, ver in zip(axes, versions):
            data = payloads[ver]
            labels = data['labels']
            x = np.arange(len(labels))

            rects_default = ax.bar(
                x - bar_width / 2,
                data['default_mean'],
                bar_width,
                yerr=data['default_std'],
                capsize=1.8,
                error_kw={'linewidth': 0.8, 'color': '#333333'},
                color=color_default,
                alpha=0.9,
                zorder=3
            )

            rects_tax = ax.bar(
                x + bar_width / 2,
                data['taxonomic_mean'],
                bar_width,
                yerr=data['taxonomic_std'],
                capsize=1.8,
                error_kw={'linewidth': 0.8, 'color': '#333333'},
                color=color_tax,
                alpha=0.9,
                zorder=3
            )

            # Rótulos numéricos acima das barras
            for rects, stds in [(rects_default, data['default_std']), (rects_tax, data['taxonomic_std'])]:
                for rect, std in zip(rects, stds):
                    height = rect.get_height()
                    ax.annotate(
                        f'{height:.1f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height + std),
                        xytext=(0, 1.5),
                        textcoords='offset points',
                        ha='center',
                        va='bottom',
                        fontsize=4.8,
                        color='#333333',
                        zorder=4
                    )

            # Linha tracejada do Random init.
            if not pretrain and 'scratch' in data:
                scratch_val = data['scratch']
                ax.axhline(scratch_val, color='black', linestyle='--', linewidth=1.0, zorder=2)

                # Só cria caixinha local se os valores diferirem entre os painéis
                if shared_scratch is None:
                    ref_handles = [
                        Line2D([], [], color='black', linestyle='--', linewidth=1.0,
                            label=f'Random init.: {scratch_val:.2f}%')
                    ]
                    ax.legend(
                        handles=ref_handles,
                        loc='lower right',
                        fontsize=4.8,
                        handlelength=1.4,
                        handletextpad=0.4,
                        borderpad=0.3,
                        frameon=True,
                        facecolor='white',
                        framealpha=0.85,
                        edgecolor='#cccccc'
                    )

            ax.set_xlabel('Pretrained Classes')
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylim(final_ylim)
            ax.grid(axis='y', alpha=0.2, linewidth=0.5, zorder=0)

        axes[0].set_ylabel('Top-1 Acc. (%)' if pretrain else 'mIoU (%)')

        # Legenda global centralizada acima dos dois subplots em uma linha só
        legend_handles = [
            Line2D([], [], color='none', label='Mode:'),
            Line2D([], [], color=color_default, marker='o', markersize=2.5, linestyle='None', label='Default'),
            Line2D([], [], color=color_tax, marker='o', markersize=2.5, linestyle='None', label='Taxonomic'),
        ]

        if shared_scratch is not None:
            legend_handles.append(
                Line2D([], [], color='black', linestyle='--', linewidth=1.0,
                    label=f'Random init.: {shared_scratch:.2f}%')
            )

        leg = fig.legend(
            handles=legend_handles,
            loc='lower center',
            bbox_to_anchor=(0.5, 0.90),
            ncol=len(legend_handles),
            columnspacing=0.9,
            handletextpad=0.3,
            handlelength=1.1,
            borderpad=0.0,
            frameon=False
        )
        leg.legend_handles[0].set_visible(False)
        leg.get_texts()[0].set_x(-8)

        if save_path is not None:
            plt.savefig(
                save_path / filename,
                dpi=300,
                bbox_inches='tight',
                bbox_extra_artists=(leg,),
                pad_inches=0.03
            )
        plt.close(fig)
        
    def plot_baseline_relative_metric_comparison(
        self,
        filename: str,
        pretrain: bool,
        dataset: str | None,
        protocol: str | None,
        save_path: Path,
        versions: tuple[str, str] = ('modern', 'traditional'),
        num_classes_used = [1000, 500, 250, 125],
        ylim: tuple[float, float] | None = None,
    ):
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 6,
            "axes.titlesize": 6,
            "axes.labelsize": 6,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 5.5,
            "legend.title_fontsize": 5.5,
        })

        # Largura dobrada para os dois subplots lado a lado (360pt), mantendo a altura proporcional a 180pt
        single_width_pt = 180
        width_in = (single_width_pt * 2) / 72.0
        height_in = (single_width_pt / 72.0) * 0.85

        baseline = next(
            model for model in self.models
            if model.reduction_mode == 'full'
        )

        # 1. Coleta os dados das duas versões primeiro para calcular o ylim global compartilhado
        versions_payload = {}
        global_lows, global_highs = [0.0], [0.0]

        for ver in versions:
            baseline_repetitions = (
                100 * baseline.get_pretrain_repetition_top1acc(ver)
                if pretrain
                else 100 * baseline.get_finetune_repetition_miou(ver, dataset, protocol)
            )
            baseline_raw_mean = np.mean(baseline_repetitions)

            series_data = []
            for num_classes in num_classes_used:
                models = [
                    model for model in self.models
                    if model.reduction_mode == 'default'
                    and model.pretrained_classes == num_classes
                ]
                models.sort(key=lambda model: model.pretrained_images)

                if not models:
                    continue

                x, means, stds, raw_accs = [], [], [], []
                for model in models:
                    repetitions = (
                        model.get_pretrain_repetition_top1acc(ver)
                        if pretrain
                        else model.get_finetune_repetition_miou(ver, dataset, protocol)
                    )
                    repetitions *= 100
                    differences = repetitions - baseline_repetitions

                    x.append(model.pretrained_images)
                    means.append(np.mean(differences))
                    stds.append(np.std(differences, ddof=1))
                    raw_accs.append(np.mean(repetitions))

                x, means, stds = np.array(x), np.array(means), np.array(stds)
                global_lows.extend(means - stds)
                global_highs.extend(means + stds)
                series_data.append({
                    'num_classes': num_classes,
                    'x': x,
                    'means': means,
                    'stds': stds,
                    'last_raw': raw_accs[-1]
                })

            scratch_info = None
            if not pretrain:
                scratch = next(model for model in self.models if model.model_name == 'Scratch')
                miou_repetitions = 100 * scratch.get_finetune_repetition_miou(ver, dataset, protocol)
                mean_diff = np.mean(miou_repetitions - baseline_repetitions)
                raw_scratch_mean = np.mean(miou_repetitions)
                scratch_info = (mean_diff, raw_scratch_mean)
                global_lows.append(mean_diff)

            versions_payload[ver] = {
                'baseline_raw_mean': baseline_raw_mean,
                'series_data': series_data,
                'scratch_info': scratch_info,
            }

        # Verifica se o valor bruto do Random init. é igual nos dois subplots
        raw_scratch_vals = [
            versions_payload[ver]['scratch_info'][1]
            for ver in versions
            if versions_payload[ver]['scratch_info'] is not None
        ]
        shared_raw_scratch = (
            raw_scratch_vals[0]
            if len(raw_scratch_vals) == len(versions) and np.allclose(raw_scratch_vals, raw_scratch_vals[0])
            else None
        )

        # Calcula ylim global compartilhado
        if ylim is not None:
            final_ylim = ylim
        else:
            y_span = max(global_highs) - min(global_lows)
            y_margin = max(0.08 * y_span, 0.4)
            ymin = min(global_lows) - y_margin
            ymax = max(global_highs) + y_margin
            total_y = ymax - ymin

            for payload in versions_payload.values():
                if payload['scratch_info'] is not None:
                    mean_diff, _ = payload['scratch_info']
                    min_needed_y = mean_diff - total_y * 0.16
                    if min_needed_y < ymin:
                        ymin = min_needed_y

            final_ylim = (ymin, ymax)

        total_y = final_ylim[1] - final_ylim[0]

        # 2. Cria figura 1x2 com eixo Y compartilhado
        fig, axes = plt.subplots(
            1, 2,
            figsize=(width_in, height_in),
            sharey=True,
            gridspec_kw={'wspace': 0.06}
        )

        strong_colors = [
            "#46B0ED",  # Azul royal intenso
            "#E66F2F",  # Laranja queimado vibrante
            "#0C7014",  # Roxo forte
            '#C8102E',  # Vermelho carmim forte
        ]

        class_handles = [Line2D([], [], color='none', label='Classes:')]
        for idx, num_classes in enumerate(num_classes_used):
            class_handles.append(
                Line2D([], [], color=strong_colors[idx % len(strong_colors)],
                    marker='o', markersize=2.5, linestyle='None', label=f"{num_classes}")
            )

        if shared_raw_scratch is not None:
            class_handles.append(
                Line2D([], [], color='black', linestyle='--', linewidth=1.0,
                    label=f'Random init.: {shared_raw_scratch:.2f}%')
            )

        # 3. Plota cada subplot (sem título)
        for ax, ver in zip(axes, versions):
            payload = versions_payload[ver]
            baseline_raw_mean = payload['baseline_raw_mean']
            series_data = payload['series_data']
            scratch_info = payload['scratch_info']

            ax.axhline(0, color='#555555', linestyle='-', linewidth=0.9, alpha=0.75, zorder=1)
            ref_handles = [
                Line2D([], [], color='#555555', linestyle='-', linewidth=0.9, alpha=0.75,
                    label=f'Baseline: {baseline_raw_mean:.2f}%')
            ]

            end_annotations = []
            for idx, s in enumerate(series_data):
                line_color = strong_colors[idx % len(strong_colors)]
                lower = s['means'] - s['stds']
                upper = s['means'] + s['stds']

                ax.plot(
                    s['x'],
                    s['means'],
                    color=line_color,
                    marker='o',
                    markersize=2.5,
                    linewidth=1.15,
                    zorder=3
                )

                lines = ax.vlines(
                    s['x'],
                    lower,
                    upper,
                    colors=line_color,
                    linewidth=2.2,
                    alpha=0.6,
                    zorder=2
                )
                lines.set_capstyle('round')

                end_annotations.append({
                    'x': s['x'][-1],
                    'y': s['means'][-1],
                    'text': f"{s['last_raw']:.2f}%",
                    'color': line_color
                })

            ax.set_xscale('log')
            ax.set_xticks([20_000, 40_000, 80_000, 160_000, 320_000, 640_000, 1_280_000])
            ax.set_xticklabels(['20k', '40k', '80k', '160k', '320k', '640k', '1.28M'], rotation=30)
            ax.set_xlim(15_000, 2_800_000)
            ax.set_ylim(final_ylim)

            # Anti-colisão 2D (só ajusta Y se houver sobreposição real no eixo X também)
            end_annotations.sort(key=lambda item: item['y'], reverse=True)
            min_gap_y = total_y * 0.055
            min_gap_x_log = 0.28  # Largura aproximada do texto em escala log10

            placed = []
            for item in end_annotations:
                x_log = np.log10(item['x'])
                adj_y = item['y']

                while True:
                    conflict = False
                    for px_log, py in placed:
                        if abs(x_log - px_log) < min_gap_x_log and abs(adj_y - py) < min_gap_y:
                            adj_y = py - min_gap_y
                            conflict = True
                            break
                    if not conflict:
                        break

                placed.append((x_log, adj_y))

                ax.annotate(
                    item['text'],
                    xy=(item['x'], item['y']),
                    xytext=(item['x'] * 1.15, adj_y),
                    fontsize=4.6,
                    fontweight='bold',
                    color=item['color'],
                    va='center',
                    ha='left',
                    zorder=4
                )

            if scratch_info is not None:
                mean_diff, raw_scratch_mean = scratch_info
                ax.axhline(mean_diff, color='black', linestyle='--', linewidth=1.0, zorder=2)
                if shared_raw_scratch is None:
                    ref_handles.append(
                        Line2D([], [], color='black', linestyle='--', linewidth=1.0,
                            label=f'Random init.: {raw_scratch_mean:.2f}%')
                    )

            ax.set_xlabel('Pretrained Images')

            ax.legend(
                handles=ref_handles,
                loc='lower right',
                fontsize=4.8,
                handlelength=1.4,
                handletextpad=0.4,
                borderpad=0.3,
                labelspacing=0.25,
                frameon=True,
                facecolor='white',
                framealpha=0.85,
                edgecolor='#cccccc'
            )

            ax.grid(alpha=0.2, linewidth=0.5, zorder=0)

        axes[0].set_ylabel('Top-1 Acc. Diff (pp)' if pretrain else 'mIoU Diff (pp)')

        # Legenda global centralizada acima dos dois subplots em uma linha só, mantendo a mesma altura do plot único
        leg_classes = fig.legend(
            handles=class_handles,
            loc='lower center',
            bbox_to_anchor=(0.5, 0.90),
            ncol=len(class_handles),
            columnspacing=0.7,
            handletextpad=0.25,
            handlelength=1.0,
            borderpad=0.0,
            frameon=False
        )
        leg_classes.legend_handles[0].set_visible(False)
        leg_classes.get_texts()[0].set_x(-8)

        if save_path is not None:
            plt.savefig(
                save_path / filename,
                dpi=300,
                bbox_inches='tight',
                bbox_extra_artists=(leg_classes,),
                pad_inches=0.03
            )
        plt.close(fig)

        

