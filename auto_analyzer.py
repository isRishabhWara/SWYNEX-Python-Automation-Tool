import argparse
import logging
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for uninterrupted automation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class UniversalAutoAnalyzer:
    """Dataset-agnostic automation script that auto-feeds 12 general prompts."""

    DEFAULT_PROMPTS = [
        "I need an overview of the dataset",
        "I need missing values analysis",
        "I need duplicate rows check",
        "I need the data cleaned",
        "I need mean of the data",
        "I need outlier detection",
        "I need data distribution and skewness",
        "I need min, max, and range of the data",
        "I need correlation analysis",
        "I need categorical frequency analysis",
        "I need feature variance and spread",
        "I need normalized and encoded ML-ready data",
    ]

    def __init__(self, filepath: str, output_dir: str = "outputs"):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"Input file not found: {self.filepath}")

        self.output_dir = Path(output_dir)
        self.diagram_dir = self.output_dir / "diagrams"
        self.diagram_dir.mkdir(parents=True, exist_ok=True)

        self.raw_df = pd.read_csv(self.filepath)
        self.df = self.raw_df.copy()
        self.report_sections: list[str] = [
            "# Automated Universal Data Analysis Report",
            f"**Dataset:** `{self.filepath.name}`  ",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
        ]

    @property
    def numeric_cols(self) -> list[str]:
        return self.df.select_dtypes(include=[np.number]).columns.tolist()

    @property
    def cat_cols(self) -> list[str]:
        return self.df.select_dtypes(exclude=[np.number]).columns.tolist()

    def _record(self, step: int, prompt: str, text_summary: str, diagram_name: str | None = None):
        """Print results to console and append them to the Markdown report."""
        header = f"[{step:02d}] Prompt: \"{prompt}\""
        print(f"\n{'=' * 70}\n{header}\n{'=' * 70}")
        print(text_summary)
        if diagram_name:
            print(f"[Diagram Saved] -> {self.diagram_dir / diagram_name}")

        self.report_sections.append(f"## {step}. Prompt: *\"{prompt}\"*")
        self.report_sections.append(text_summary)
        if diagram_name:
            self.report_sections.append(f"\n![{diagram_name}](diagrams/{diagram_name})\n")
        self.report_sections.append("---\n")

    # --- 1. Overview ---
    def prompt_overview(self, step: int, prompt: str):
        dtype_counts = self.df.dtypes.astype(str).value_counts()
        mem_kb = self.df.memory_usage(deep=True).sum() / 1024
        summary = (
            f"- **Rows:** {self.df.shape[0]}\n"
            f"- **Columns:** {self.df.shape[1]}\n"
            f"- **Numeric Columns:** {len(self.numeric_cols)}\n"
            f"- **Categorical/Text Columns:** {len(self.cat_cols)}\n"
            f"- **Memory Usage:** {mem_kb:.2f} KB"
        )

        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(dtype_counts.index, dtype_counts.values, color="#4a86e8")
        ax.set_title("Dataset Column Data Types", fontweight="bold")
        ax.set_ylabel("Number of Columns")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    int(bar.get_height()), ha="center", va="bottom")
        plt.tight_layout()
        fname = "01_overview.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 2. Missing Values ---
    def prompt_missing(self, step: int, prompt: str):
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df) * 100).round(2)
        miss_df = pd.DataFrame({"Missing Count": missing, "Missing (%)": missing_pct})
        miss_nonzero = miss_df[miss_df["Missing Count"] > 0].sort_values("Missing (%)", ascending=False)

        if miss_nonzero.empty:
            summary = "No missing values detected in any column."
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, "0 Missing Values Across All Columns", ha="center", va="center",
                    fontsize=13, fontweight="bold", color="#2e7d32")
            ax.axis("off")
        else:
            summary = miss_nonzero.to_markdown()
            fig, ax = plt.subplots(figsize=(8, max(3.5, 0.5 * len(miss_nonzero))))
            bars = ax.barh(miss_nonzero.index, miss_nonzero["Missing (%)"], color="#e06666")
            ax.invert_yaxis()
            ax.set_xlabel("Missing Percentage (%)")
            ax.set_title("Missing Values by Column", fontweight="bold")
            for bar, cnt in zip(bars, miss_nonzero["Missing Count"]):
                ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                        f"{bar.get_width():.1f}% ({cnt})", va="center")
            ax.set_xlim(0, min(115, miss_nonzero["Missing (%)"].max() + 18))

        plt.tight_layout()
        fname = "02_missing_values.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 3. Duplicate Check ---
    def prompt_duplicates(self, step: int, prompt: str):
        dup_count = int(self.df.duplicated().sum())
        unique_count = len(self.df) - dup_count
        dup_pct = (dup_count / len(self.df)) * 100
        summary = (
            f"- **Unique Rows:** {unique_count}\n"
            f"- **Duplicate Rows:** {dup_count} ({dup_pct:.2f}%)"
        )

        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(["Unique Rows", "Duplicate Rows"], [unique_count, dup_count],
                      color=["#6aa84f", "#cc0000"])
        ax.set_title("Unique vs. Duplicate Rows", fontweight="bold")
        ax.set_ylabel("Row Count")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{int(bar.get_height())}", ha="center", va="bottom", fontweight="bold")
        plt.tight_layout()
        fname = "03_duplicates.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 4. Data Cleaning ---
    def prompt_clean_data(self, step: int, prompt: str):
        nulls_before = int(self.df.isnull().sum().sum())
        rows_before = len(self.df)

        df = self.df.copy()
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df = df.drop_duplicates()

        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].median())

        for col in df.select_dtypes(exclude=[np.number]).columns:
            if df[col].isnull().any():
                mode_vals = df[col].mode()
                fill_val = mode_vals[0] if not mode_vals.empty else "Unknown"
                df[col] = df[col].fillna(fill_val)

        self.df = df
        nulls_after = int(self.df.isnull().sum().sum())
        rows_after = len(self.df)

        cleaned_path = self.output_dir / "cleaned_dataset.csv"
        self.df.to_csv(cleaned_path, index=False)

        summary = (
            f"- **Standardized Headers:** Converted all column names to `snake_case`\n"
            f"- **Rows:** {rows_before} -> {rows_after} (removed {rows_before - rows_after} duplicates)\n"
            f"- **Total Missing Values:** {nulls_before} -> {nulls_after} (imputed with median/mode)\n"
            f"- **Cleaned File Saved:** `{cleaned_path}`"
        )

        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(["Before Cleaning", "After Cleaning"], [nulls_before, nulls_after],
                      color=["#e69138", "#38761d"])
        ax.set_title("Total Missing Values: Before vs. After Cleaning", fontweight="bold")
        ax.set_ylabel("Missing Cell Count")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{int(bar.get_height())}", ha="center", va="bottom", fontweight="bold")
        plt.tight_layout()
        fname = "04_data_cleaned.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 5. Mean of the Data ---
    def prompt_mean(self, step: int, prompt: str):
        cols = self.numeric_cols
        if not cols:
            self._record(step, prompt, "No numeric columns available.")
            return

        stats = pd.DataFrame({
            "Column": cols,
            "Mean": [round(self.df[c].mean(), 3) for c in cols],
            "Median": [round(self.df[c].median(), 3) for c in cols],
            "Std Dev": [round(self.df[c].std(), 3) for c in cols],
        })
        summary = stats.to_markdown(index=False)

        # Normalize Mean & Median to 0-100% of column range so all features fit one clear diagram
        plot_cols = cols[:10]
        norm_means, norm_medians = [], []
        for c in plot_cols:
            cmin, cmax = self.df[c].min(), self.df[c].max()
            span = (cmax - cmin) if cmax > cmin else 1.0
            norm_means.append(((self.df[c].mean() - cmin) / span) * 100)
            norm_medians.append(((self.df[c].median() - cmin) / span) * 100)

        y = np.arange(len(plot_cols))
        fig, ax = plt.subplots(figsize=(9, max(4, 0.55 * len(plot_cols))))
        ax.barh(y - 0.18, norm_means, height=0.35, label="Mean (relative %)", color="#3d85c6")
        ax.barh(y + 0.18, norm_medians, height=0.35, label="Median (relative %)", color="#f6b26b")
        ax.set_yticks(y)
        ax.set_yticklabels(plot_cols)
        ax.invert_yaxis()
        ax.set_xlabel("Position Within Column's Min–Max Range (%)")
        ax.set_title("Mean vs. Median Across Numeric Columns (Annotated with Actual Mean)", fontweight="bold")
        for idx, c in enumerate(plot_cols):
            ax.text(max(norm_means[idx], norm_medians[idx]) + 1.5, idx,
                    f"Mean={self.df[c].mean():.2f}", va="center", fontsize=9)
        ax.set_xlim(0, 125)
        ax.legend(loc="lower right")
        plt.tight_layout()
        fname = "05_mean_analysis.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 6. Outlier Detection ---
    def prompt_outliers(self, step: int, prompt: str):
        cols = self.numeric_cols
        if not cols:
            self._record(step, prompt, "No numeric columns available.")
            return

        rows = []
        z_data, labels = [], []
        for c in cols[:10]:
            s = self.df[c]
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            out_cnt = int(((s < low) | (s > high)).sum())
            rows.append({
                "Column": c,
                "Lower Bound": round(low, 2),
                "Upper Bound": round(high, 2),
                "Outliers": out_cnt,
                "Outlier (%)": round((out_cnt / len(s)) * 100, 2),
            })
            std = s.std()
            z_scores = (s - s.mean()) / std if std > 0 else pd.Series(0, index=s.index)
            z_data.append(z_scores.values)
            labels.append(f"{c} ({out_cnt})")

        summary = pd.DataFrame(rows).to_markdown(index=False)

        fig, ax = plt.subplots(figsize=(9, max(4, 0.55 * len(labels))))
        ax.boxplot(
            z_data,
            vert=False,
            patch_artist=True,
            boxprops=dict(facecolor="#cfe2f3", color="#1f4e79"),
            medianprops=dict(color="#1f4e79", linewidth=2),
            flierprops=dict(marker="o", markerfacecolor="red", markersize=4, alpha=0.6),
        )
        ax.set_yticks(range(1, len(labels) + 1))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.axvline(0, color="darkorange", linestyle="--", linewidth=1.2, label="Mean (Z=0)")
        ax.set_xlabel("Standardized Value (Z-Score)")
        ax.set_title("Outlier Detection Across Numeric Columns (Red = Outliers)", fontweight="bold")
        ax.legend(loc="upper right")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        fname = "06_outliers.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 7. Distribution & Skewness ---
    def prompt_skewness(self, step: int, prompt: str):
        cols = self.numeric_cols
        if not cols:
            self._record(step, prompt, "No numeric columns available.")
            return

        skews = [round(self.df[c].skew(), 3) for c in cols]
        shapes = [
            "Right-Skewed" if sk > 0.5 else ("Left-Skewed" if sk < -0.5 else "Approx. Symmetric")
            for sk in skews
        ]
        skew_df = pd.DataFrame({"Column": cols, "Skewness": skews, "Shape": shapes})
        summary = skew_df.to_markdown(index=False)

        colors = ["#e06666" if abs(sk) > 0.5 else "#6aa84f" for sk in skews]
        fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * len(cols))))
        ax.barh(cols, skews, color=colors)
        ax.invert_yaxis()
        ax.axvline(0, color="black", linewidth=1)
        ax.axvline(0.5, color="gray", linestyle="--", linewidth=1, label="Skew Threshold (±0.5)")
        ax.axvline(-0.5, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Skewness")
        ax.set_title("Distribution Skewness by Numeric Column", fontweight="bold")
        ax.legend()
        plt.tight_layout()
        fname = "07_skewness.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 8. Min, Max, and Range ---
    def prompt_min_max(self, step: int, prompt: str):
        cols = self.numeric_cols
        if not cols:
            self._record(step, prompt, "No numeric columns available.")
            return

        rows = []
        for c in cols:
            cmin, cmax = self.df[c].min(), self.df[c].max()
            q1, q3 = self.df[c].quantile(0.25), self.df[c].quantile(0.75)
            rows.append({
                "Column": c,
                "Min": round(cmin, 2),
                "Q1 (25%)": round(q1, 2),
                "Q3 (75%)": round(q3, 2),
                "Max": round(cmax, 2),
                "Range": round(cmax - cmin, 2),
            })
        summary = pd.DataFrame(rows).to_markdown(index=False)

        plot_cols = cols[:10]
        fig, ax = plt.subplots(figsize=(9, max(4, 0.5 * len(plot_cols))))
        for idx, c in enumerate(plot_cols):
            cmin, cmax = self.df[c].min(), self.df[c].max()
            span = (cmax - cmin) if cmax > cmin else 1.0
            q1_n = (self.df[c].quantile(0.25) - cmin) / span
            q3_n = (self.df[c].quantile(0.75) - cmin) / span
            mean_n = (self.df[c].mean() - cmin) / span

            ax.plot([0, 1], [idx, idx], color="#cccccc", linewidth=3, zorder=1)
            ax.plot([q1_n, q3_n], [idx, idx], color="#3d85c6", linewidth=7, zorder=2,
                    label="IQR (25%-75%)" if idx == 0 else "")
            ax.scatter([mean_n], [idx], color="darkorange", s=60, zorder=3,
                       label="Mean" if idx == 0 else "")
            ax.text(1.03, idx, f"[{cmin:.1f} .. {cmax:.1f}]", va="center", fontsize=8.5)

        ax.set_yticks(range(len(plot_cols)))
        ax.set_yticklabels(plot_cols)
        ax.invert_yaxis()
        ax.set_xlim(-0.05, 1.35)
        ax.set_xlabel("Normalized Scale (0 = Min, 1 = Max)")
        ax.set_title("Min–Max Range, IQR & Mean Pointer per Column", fontweight="bold")
        ax.legend(loc="lower right")
        plt.tight_layout()
        fname = "08_min_max_range.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 9. Correlation Analysis ---
    def prompt_correlation(self, step: int, prompt: str):
        cols = self.numeric_cols
        if len(cols) < 2:
            self._record(step, prompt, "Need at least 2 numeric columns for correlation.")
            return

        corr = self.df[cols].corr().round(2)
        summary = corr.to_markdown()

        fig, ax = plt.subplots(figsize=(max(7, len(cols) * 0.9), max(5.5, len(cols) * 0.7)))
        sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", linewidths=0.5, ax=ax)
        ax.set_title("Numeric Feature Correlation Heatmap", fontweight="bold")
        plt.tight_layout()
        fname = "09_correlation.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 10. Categorical Frequency ---
    def prompt_categorical(self, step: int, prompt: str):
        cols = self.cat_cols
        if not cols:
            self._record(step, prompt, "No categorical columns found in this dataset.")
            return

        rows = []
        for c in cols:
            vc = self.df[c].value_counts()
            rows.append({
                "Column": c,
                "Unique Values": self.df[c].nunique(),
                "Top Category": str(vc.index[0])[:30],
                "Top Count": int(vc.iloc[0]),
            })
        summary = pd.DataFrame(rows).to_markdown(index=False)

        # Pick the best low-cardinality categorical column for a clear frequency chart
        candidates = [c for c in cols if 2 <= self.df[c].nunique() <= 15]
        target = candidates[0] if candidates else cols[0]
        top_counts = self.df[target].value_counts().head(10)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.barh(top_counts.index.astype(str), top_counts.values, color="#8e7cc3")
        ax.invert_yaxis()
        ax.set_xlabel("Count")
        ax.set_title(f"Top Category Frequencies for '{target}'", fontweight="bold")
        for bar in bars:
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                    f"{int(bar.get_width())}", va="center")
        plt.tight_layout()
        fname = "10_categorical_freq.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 11. Variance & Spread ---
    def prompt_variance(self, step: int, prompt: str):
        cols = self.numeric_cols
        if not cols:
            self._record(step, prompt, "No numeric columns available.")
            return

        rows = []
        for c in cols:
            mean_v = self.df[c].mean()
            std_v = self.df[c].std()
            var_v = self.df[c].var()
            cv = abs((std_v / mean_v) * 100) if mean_v != 0 else 0.0
            rows.append({
                "Column": c,
                "Variance": round(var_v, 2),
                "Std Dev": round(std_v, 3),
                "Coeff. of Variation (%)": round(cv, 2),
            })
        var_df = pd.DataFrame(rows).sort_values("Coeff. of Variation (%)", ascending=False)
        summary = var_df.to_markdown(index=False)

        fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * len(var_df))))
        bars = ax.barh(var_df["Column"], var_df["Coeff. of Variation (%)"], color="#45818e")
        ax.invert_yaxis()
        ax.set_xlabel("Coefficient of Variation — CV (%)")
        ax.set_title("Relative Spread (CV%) Across Numeric Columns", fontweight="bold")
        for bar in bars:
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width():.1f}%", va="center")
        plt.tight_layout()
        fname = "11_variance_spread.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- 12. Normalized & Encoded ML-Ready Data ---
    def prompt_ml_ready(self, step: int, prompt: str):
        ml_df = self.df.copy()

        # Min-Max scale all numeric columns
        for c in ml_df.select_dtypes(include=[np.number]).columns:
            cmin, cmax = ml_df[c].min(), ml_df[c].max()
            if cmax > cmin:
                ml_df[c] = (ml_df[c] - cmin) / (cmax - cmin)

        # One-hot encode low-cardinality categoricals; drop high-cardinality free text/IDs
        low_card = [c for c in self.cat_cols if ml_df[c].nunique() <= 10]
        high_card = [c for c in self.cat_cols if ml_df[c].nunique() > 10]
        ml_df = ml_df.drop(columns=high_card)
        if low_card:
            ml_df = pd.get_dummies(ml_df, columns=low_card, drop_first=True, dtype=int)

        ml_path = self.output_dir / "ml_ready_dataset.csv"
        ml_df.to_csv(ml_path, index=False)

        summary = (
            f"- **Raw Feature Count:** {self.raw_df.shape[1]}\n"
            f"- **ML-Ready Feature Count:** {ml_df.shape[1]}\n"
            f"- **One-Hot Encoded Columns:** {low_card if low_card else 'None'}\n"
            f"- **Dropped High-Cardinality Text Columns:** {high_card if high_card else 'None'}\n"
            f"- **Exported ML-Ready File:** `{ml_path}`"
        )

        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(["Raw Dataset", "ML-Ready Dataset"], [self.raw_df.shape[1], ml_df.shape[1]],
                      color=["#999999", "#3c78d8"])
        ax.set_title("Feature Count: Raw vs. ML-Ready Dataset", fontweight="bold")
        ax.set_ylabel("Number of Features (Columns)")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    f"{int(bar.get_height())}", ha="center", va="bottom", fontweight="bold")
        plt.tight_layout()
        fname = "12_ml_ready.png"
        plt.savefig(self.diagram_dir / fname, dpi=150)
        plt.close()
        self._record(step, prompt, summary, fname)

    # --- Prompt Router ---
    def execute_prompt(self, step: int, prompt: str):
        p = prompt.lower()
        if "overview" in p:
            self.prompt_overview(step, prompt)
        elif "missing" in p or "null" in p:
            self.prompt_missing(step, prompt)
        elif "duplicate" in p:
            self.prompt_duplicates(step, prompt)
        elif "clean" in p:
            self.prompt_clean_data(step, prompt)
        elif "mean" in p or "average" in p:
            self.prompt_mean(step, prompt)
        elif "outlier" in p:
            self.prompt_outliers(step, prompt)
        elif "skew" in p or "distribution" in p:
            self.prompt_skewness(step, prompt)
        elif "min" in p or "max" in p or "range" in p:
            self.prompt_min_max(step, prompt)
        elif "correlation" in p or "corr" in p:
            self.prompt_correlation(step, prompt)
        elif "categorical" in p or "frequency" in p:
            self.prompt_categorical(step, prompt)
        elif "variance" in p or "spread" in p:
            self.prompt_variance(step, prompt)
        elif "ml-ready" in p or "normaliz" in p or "encod" in p:
            self.prompt_ml_ready(step, prompt)
        else:
            logger.warning(f"Unrecognized prompt skipped: {prompt}")

    def run_all(self):
        """Auto-feed all 12 prompts and export the unified Markdown report."""
        logger.info(f"Starting automated 12-prompt analysis on '{self.filepath.name}'...")
        for idx, prompt in enumerate(self.DEFAULT_PROMPTS, start=1):
            self.execute_prompt(idx, prompt)

        report_path = self.output_dir / "full_analysis_report.md"
        report_path.write_text("\n".join(self.report_sections), encoding="utf-8")
        logger.info(f"All 12 prompts completed! Full report saved to '{report_path}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Universal 12-Prompt Automated CSV Analyzer & Diagram Generator."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to any CSV dataset.")
    parser.add_argument("-o", "--outdir", default="outputs", help="Output folder (default: outputs).")
    args = parser.parse_args()

    analyzer = UniversalAutoAnalyzer(args.input, args.outdir)
    analyzer.run_all()