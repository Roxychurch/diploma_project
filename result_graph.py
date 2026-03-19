import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import matplotlib as mpl

# ==========================================
# 全局专业可视化风格配置 (去除 Emoji，解决乱码)
# ==========================================
mpl.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.family'] = ['SimHei', 'sans-serif']  # 使用黑体解决中文显示
mpl.rcParams['axes.unicode_minus'] = False
PLOT_DPI = 150

# 定义最终的四个安全等级类别及其标准排序
TARGET_NAMES = ['公开', '内部', '敏感', '机密']


def generate_real_plots(csv_file_path):
    print(f"正在读取真实的评测报告：{csv_file_path} ...")

    if not os.path.exists(csv_file_path):
        print(f"错误：找不到文件！请确认 {csv_file_path} 是否和本脚本在同一个文件夹下。")
        return

    df = pd.read_excel(csv_file_path)

    # 预处理：清洗标签和格式
    df['真实标签'] = df['真实标签'].astype(str).str.strip()
    df['预测标签'] = df['预测标签'].astype(str).str.strip()
    df['文件格式'] = df['文件名'].apply(lambda x: str(x).split('.')[-1].upper())

    # 预处理：判断正确性 (原数据列中含有emoji，直接判断中文字符即可)
    df['正确与否'] = df['是否准确'].apply(lambda x: '正确' if '正确' in str(x) else '错误')

    # ---------------------------------------------------------
    # 图1：真实异构数据集分布与平均处理耗时
    # ---------------------------------------------------------
    df_counts = df['文件格式'].value_counts().reset_index()
    df_counts.columns = ['文件格式', '文件数量']
    df_time = df.groupby('文件格式')['耗时(秒)'].mean().reset_index()

    fig, ax1 = plt.subplots(figsize=(6, 5), dpi=PLOT_DPI)
    sns.barplot(x='文件格式', y='文件数量', data=df_counts, palette=sns.color_palette("Set2"), ax=ax1, alpha=0.8)
    ax1.set_ylabel('采集评测文件数量 (个)', color='#555555', fontsize=12, fontweight='bold')

    ax2 = ax1.twinx()
    sns.lineplot(x='文件格式', y='耗时(秒)', data=df_time, marker='o', color='#d62728', linewidth=2.5, ax=ax2)
    ax2.set_ylabel('平均处理耗时 (秒)', color='#d62728', fontsize=12, fontweight='bold')

    plt.title('[数据预处理]\n真实异构数据集分布与不同格式平均处理耗时', fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig('real_plot_1_data_distribution.png')
    plt.close()
    print("图1已生成：real_plot_1_data_distribution.png")

    # ---------------------------------------------------------
    # 图2：混合双引擎效能监控 (耗时分布箱线图+散点图)
    # ---------------------------------------------------------
    plt.figure(figsize=(6, 5), dpi=PLOT_DPI)
    sns.boxplot(x='处理引擎', y='耗时(秒)', data=df, palette='pastel', width=0.5)
    sns.stripplot(x='处理引擎', y='耗时(秒)', data=df, color=".25", alpha=0.6, jitter=True)

    plt.title('[混合双引擎架构效能分析]\n正则拦截与 RAG 大模型语义兜底耗时差异', fontsize=13, fontweight='bold', pad=15)
    plt.xlabel('系统分流处理引擎', fontsize=12, fontweight='bold')
    plt.ylabel('单文件处理耗时 (秒)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('real_plot_2_engine_latency.png')
    plt.close()
    print("图2已生成：real_plot_2_engine_latency.png")

    # ---------------------------------------------------------
    # 图3：真实数据多分类定级混淆矩阵验证
    # ---------------------------------------------------------
    present_labels = [label for label in TARGET_NAMES if
                      label in df['真实标签'].unique() or label in df['预测标签'].unique()]
    cm = confusion_matrix(df['真实标签'], df['预测标签'], labels=present_labels)

    plt.figure(figsize=(6, 5), dpi=PLOT_DPI)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=present_labels, yticklabels=present_labels,
                square=True, cbar=False, annot_kws={"size": 14, "weight": "bold"})

    plt.xlabel('系统自动化预测等级 (Predicted)', fontsize=12, fontweight='bold')
    plt.ylabel('人工审计真实等级 (Actual)', fontsize=12, fontweight='bold')
    plt.title('[模型构建与评估]\n混合双引擎系统真实测试集定级混淆矩阵', fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig('real_plot_3_confusion_matrix.png')
    plt.close()
    print("图3已生成：real_plot_3_confusion_matrix.png")

    # ---------------------------------------------------------
    # 图4：不同安全等级的系统定级准确率分布
    # ---------------------------------------------------------
    acc_df = df.groupby(['真实标签', '正确与否']).size().unstack(fill_value=0)

    if '错误' not in acc_df.columns:
        acc_df['错误'] = 0
    if '正确' not in acc_df.columns:
        acc_df['正确'] = 0

    acc_df = acc_df[['正确', '错误']]
    acc_df = acc_df.reindex(present_labels).fillna(0)

    plt.figure(figsize=(6, 5), dpi=PLOT_DPI)
    acc_df.plot(kind='bar', stacked=True, color=['#2ca02c', '#d62728'], ax=plt.gca(), alpha=0.85)

    plt.title('[定级可解释性与效能分析]\n不同核心安全等级下的系统定级准确率分布', fontsize=13, fontweight='bold',
              pad=15)
    plt.xlabel('企业真实安全等级', fontsize=12, fontweight='bold')
    plt.ylabel('系统定级文件数量 (个)', fontsize=12, fontweight='bold')
    plt.xticks(rotation=0)
    plt.legend(title='定级判定', loc='upper right')
    plt.tight_layout()
    plt.savefig('real_plot_4_accuracy_distribution.png')
    plt.close()
    print("图4已生成：real_plot_4_accuracy_distribution.png")


if __name__ == "__main__":
    # 使用绝对路径定位当前文件目录下的 CSV 文件，彻底解决找不到文件的问题
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    CSV_FILE_NAME = "学术评测报告_1773489589.xlsx"
    CSV_FILE_PATH = os.path.join(BASE_DIR, CSV_FILE_NAME)

    print("开始生成您的网络安全方向复试 PPT 专属高清图表...")
    print("-------------------------------------------------")
    generate_real_plots(CSV_FILE_PATH)
    print("-------------------------------------------------")
    print("成功！所有图表已在当前目录下生成完毕。")