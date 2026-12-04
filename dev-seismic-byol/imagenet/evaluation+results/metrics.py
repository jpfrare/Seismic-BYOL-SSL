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

    def plot_tax_x_default(
    data: dict,
    pretrain: bool,
    save_path: Path | None = None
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

        width_pt = 180
        width_in = width_pt / 72.0
        height_in = width_in * 0.85

        labels = data['labels']
        x = np.arange(len(labels))
        bar_width = 0.34

        fig, ax = plt.subplots(figsize=(width_in, height_in))

        color_default = '#1f77b4'
        color_tax = '#ff7f0e'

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

        # Rótulos numéricos acima das barras com a fonte reduzida (5.2)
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
                    fontsize=5.2,
                    color='#333333',
                    zorder=4
                )

        # Linha do Random init. (caso exista no dicionário e não seja pretrain)
        if not pretrain and 'scratch' in data:
            # Garante que fique em porcentagem (0-100) caso get_tax_x_default retorne em [0, 1]
            scratch_val = data['scratch'] * 100 if data['scratch'] <= 1.0 else data['scratch']
            
            ax.axhline(scratch_val, color='black', linestyle='--', linewidth=1.0, zorder=2)
            ax.text(
                0.98, scratch_val + 0.5,
                f'Random init.: {scratch_val:.2f}%',
                transform=ax.get_yaxis_transform(),
                fontsize=5.2,
                color='black',
                va='bottom',
                ha='right',
                zorder=2
            )

        ax.set_xlabel('Pretrained Classes')
        ax.set_ylabel('Top-1 Acc. (%)' if pretrain else 'mIoU (%)')

        ax.set_xticks(x)
        ax.set_xticklabels(labels)

        # Legenda 100% horizontal, centralizada, sem borda e com marcador limpo
        legend_handles = [
            Line2D([], [], color='none', label='Mode:'),
            Line2D([], [], color=color_default, marker='o', markersize=2.5, linestyle='None', label='Default'),
            Line2D([], [], color=color_tax, marker='o', markersize=2.5, linestyle='None', label='Taxonomic'),
        ]

        leg = ax.legend(
            handles=legend_handles,
            loc='lower center',
            bbox_to_anchor=(0.5, 1.01),
            ncol=len(legend_handles),
            columnspacing=0.8,
            handletextpad=0.2,
            handlelength=0.8,
            borderpad=0.0,
            frameon=False
        )
        leg.legend_handles[0].set_visible(False)
        leg.get_texts()[0].set_x(-8)

        # Respiro no topo para os números acima das barras não encostarem na borda
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 1.12)

        ax.grid(axis='y', alpha=0.2, linewidth=0.5, zorder=0)

        plt.tight_layout(pad=0.1)

        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        plt.close(fig)
        
    def plot_baseline_relative_metric(
        self, 
        pretrain: bool, 
        version: str, 
        dataset: str | None, 
        protocol: str | None, 
        save_path: Path, 
        num_classes_used = [1000, 500, 250, 125]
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

        width_pt = 180
        width_in = width_pt / 72.0
        height_in = width_in * 0.85

        baseline = next(
            model for model in self.models
            if model.reduction_mode == 'full'
        )

        baseline_repetitions = (
            100 * baseline.get_pretrain_repetition_top1acc(version) 
            if pretrain 
            else 100 * baseline.get_finetune_repetition_miou(version, dataset, protocol)
        )
        baseline_raw_mean = np.mean(baseline_repetitions)

        # 1. Coleta todos os dados primeiro para avaliar o nível de ruído/sobreposição
        series_data = []
        all_lows, all_highs = [0.0], [0.0]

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
                    model.get_pretrain_repetition_top1acc(version) 
                    if pretrain 
                    else model.get_finetune_repetition_miou(version, dataset, protocol)
                )
                repetitions *= 100
                differences = repetitions - baseline_repetitions

                x.append(model.pretrained_images)
                means.append(np.mean(differences))
                stds.append(np.std(differences, ddof=1))
                raw_accs.append(np.mean(repetitions))

            x, means, stds = np.array(x), np.array(means), np.array(stds)
            all_lows.extend(means - stds)
            all_highs.extend(means + stds)
            series_data.append({
                'num_classes': num_classes,
                'x': x,
                'means': means,
                'stds': stds,
                'last_raw': raw_accs[-1]
            })

        # Calcula o índice de poluição visual (tamanho médio do desvio padrão vs. amplitude total do eixo Y)
        y_span = max(all_highs) - min(all_lows)
        mean_std = np.mean([np.mean(s['stds']) for s in series_data]) if series_data else 0
        is_cluttered = (mean_std / y_span) > 0.12 if y_span > 0 else False

        fig, ax = plt.subplots(figsize=(width_in, height_in))

        # Linha horizontal discreta no zero
        ax.axhline(0, color='#555555', linestyle='-', linewidth=0.8, alpha=0.65, zorder=1)

        legend_handles = [Line2D([], [], color='none', label='Classes:')]
        end_annotations = []

        # 2. Plota usando errorbar (se limpo) ou fill_between (se muito sobreposto)
        for s in series_data:
            if is_cluttered:
                line, = ax.plot(
                    s['x'], s['means'],
                    marker='o', markersize=2.5, linewidth=1.1, zorder=3
                )
                line_color = line.get_color()
                ax.fill_between(
                    s['x'], s['means'] - s['stds'], s['means'] + s['stds'],
                    color=line_color, alpha=0.14, linewidth=0, zorder=2
                )
            else:
                eb = ax.errorbar(
                    s['x'], s['means'], yerr=s['stds'],
                    marker='o', markersize=2.5, capsize=1.8, linewidth=1.0, zorder=3
                )
                line_color = eb[0].get_color()

            legend_handles.append(
                Line2D([], [], color=line_color, marker='o', markersize=2.5, linestyle='None', label=f"{s['num_classes']}")
            )

            end_annotations.append({
                'x': s['x'][-1],
                'y': s['means'][-1],
                'text': f"{s['last_raw']:.2f}%",
                'color': line_color
            })

        # Configura escalas e limites antes de resolver colisões de texto
        ax.set_xscale('log')
        ax.set_xticks([20_000, 40_000, 80_000, 160_000, 320_000, 640_000, 1_280_000])
        ax.set_xticklabels(['20k', '40k', '80k', '160k', '320k', '640k', '1.28M'], rotation=30)
        ax.set_xlim(15_000, 2_800_000)

        y_margin = max(0.08 * y_span, 0.4)
        ax.set_ylim(min(all_lows) - y_margin, max(all_highs) + y_margin)
        ymin, ymax = ax.get_ylim()
        total_y = ymax - ymin

        # 3. Anti-colisão automático para os rótulos percentuais finais (empilha verticalmente se estiverem perto)
        end_annotations.sort(key=lambda item: item['y'])
        min_gap_y = total_y * 0.065  # Espaçamento mínimo proporcional à altura do gráfico

        adjusted_ys = [item['y'] for item in end_annotations]
        for i in range(1, len(adjusted_ys)):
            if adjusted_ys[i] - adjusted_ys[i - 1] < min_gap_y:
                adjusted_ys[i] = adjusted_ys[i - 1] + min_gap_y

        for item, adj_y in zip(end_annotations, adjusted_ys):
            ax.annotate(
                item['text'],
                xy=(item['x'], item['y']),
                xytext=(item['x'] * 1.12, adj_y),
                fontsize=4.6,
                fontweight='bold',
                color=item['color'],
                va='center',
                ha='left',
                zorder=4
            )

        # 4. Baseline sempre acima da linha do zero, com offset proporcional à escala do gráfico
        ax.text(
            0.98, total_y * 0.015, 
            f'Baseline: {baseline_raw_mean:.2f}%', 
            transform=ax.get_yaxis_transform(),
            fontsize=5.2,
            color='#444444',
            va='bottom',
            ha='right',
            zorder=2
        )

        # 5. Posicionamento adaptativo do Random init. (escolhe o lado com menos curvas por perto)
        if not pretrain:
            scratch = next(model for model in self.models if model.model_name == 'Scratch')
            miou_repetitions = 100 * scratch.get_finetune_repetition_miou(version, dataset, protocol)
            mean_diff = np.mean(miou_repetitions - baseline_repetitions)
            raw_scratch_mean = np.mean(miou_repetitions)

            # Garante que a linha do scratch caiba no eixo Y
            if mean_diff < ymin + total_y * 0.05:
                ax.set_ylim(mean_diff - total_y * 0.12, ymax)
                ymin, ymax = ax.get_ylim()
                total_y = ymax - ymin

            ax.axhline(mean_diff, color='black', linestyle='--', linewidth=1.0, zorder=2)

            # Mede a distância mínima das curvas na esquerda vs. direita para escolher onde por o texto
            left_dist = min(abs(s['means'][0] - mean_diff) for s in series_data)
            right_dist = min(abs(s['means'][-1] - mean_diff) for s in series_data)
            
            if right_dist > left_dist * 1.2:
                x_pos, h_align = 0.98, 'right'
            else:
                x_pos, h_align = 0.02, 'left'

            # Decide se coloca o texto acima ou abaixo da linha tracejada
            place_below = (mean_diff - ymin) > total_y * 0.12 and any(
                0 < (s['means'][0 if h_align == 'left' else -1] - mean_diff) < total_y * 0.12
                for s in series_data
            )
            y_pos = mean_diff - (total_y * 0.015) if place_below else mean_diff + (total_y * 0.015)
            v_align = 'top' if place_below else 'bottom'

            ax.text(
                x_pos, y_pos, 
                f'Random init.: {raw_scratch_mean:.2f}%', 
                transform=ax.get_yaxis_transform(),
                fontsize=5.2,
                color='black',
                va=v_align,
                ha=h_align,
                zorder=2
            )

        ax.set_xlabel('Pretrained Images')
        ax.set_ylabel('Top-1 Acc. Diff (pp)' if pretrain else 'mIoU Diff (pp)')

        leg = ax.legend(
            handles=legend_handles,
            loc='lower center',
            bbox_to_anchor=(0.5, 1.01),
            ncol=len(legend_handles),
            columnspacing=0.6,
            handletextpad=0.2,
            handlelength=0.8,
            borderpad=0.0,
            frameon=False
        )
        leg.legend_handles[0].set_visible(False)
        leg.get_texts()[0].set_x(-8)

        ax.grid(alpha=0.2, linewidth=0.5, zorder=0)
        plt.tight_layout(pad=0.1)

        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        plt.close(fig)

        

