"""Report generation (CSV/PDF)."""
from __future__ import annotations
import os
import json
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional

def save_dataset_reports(combined_df: pd.DataFrame, quality_issues_df: pd.DataFrame, missing_features: Dict[str, Any],
                         synthetic_report: Dict[str, Any], output_dir: str = "reports") -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    paths = {}
    p = os.path.join(output_dir, "dataset_quality_report.csv")
    quality_issues_df.to_csv(p, index=False)
    paths["quality_report"] = p

    mf_rows = []
    for k, v in missing_features.items():
        for item in (v if isinstance(v, list) else [v]):
            mf_rows.append({"category": k, "item": item})
    p = os.path.join(output_dir, "missing_features_report.csv")
    pd.DataFrame(mf_rows).to_csv(p, index=False)
    paths["missing_features_report"] = p

    p = os.path.join(output_dir, "synthetic_generation_report.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(synthetic_report, f, indent=2, ensure_ascii=False, default=str)
    paths["synthetic_report"] = p

    # summary
    summary = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "total_rows": int(len(combined_df)),
        "total_columns": int(combined_df.shape[1]),
        "original_rows": int((combined_df.get("data_source") == "Original").sum()) if "data_source" in combined_df.columns else None,
        "synthetic_rows": int((combined_df.get("data_source") == "Synthetic").sum()) if "data_source" in combined_df.columns else None,
        "default_rate": float(pd.to_numeric(combined_df.get("default_flag"), errors="coerce").mean()) if "default_flag" in combined_df.columns and pd.to_numeric(combined_df["default_flag"], errors="coerce").notna().any() else None,
    }
    p = os.path.join(output_dir, "dataset_summary.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    paths["summary"] = p
    return paths


def generate_pdf_report(summary: Dict[str, Any], model_comparison: Optional[pd.DataFrame], prediction: Optional[Dict[str, Any]], out_path: str) -> str:
    """Generate a simple PDF report. Falls back to text file if reportlab unavailable."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, ListFlowable, ListItem
        doc = SimpleDocTemplate(out_path, pagesize=A4)
        styles = getSampleStyleSheet()
        story = []
        story.append(Paragraph("Loan Risk Prediction - Project Report", styles['Title']))
        story.append(Paragraph(f"Generated: {datetime.utcnow().isoformat()}Z", styles['Normal']))
        story.append(Spacer(1, 12))
        story.append(Paragraph("Dataset Summary", styles['Heading2']))
        for k, v in summary.items():
            story.append(Paragraph(f"<b>{k}</b>: {v}", styles['Normal']))
        story.append(Spacer(1, 12))
        if model_comparison is not None and not model_comparison.empty:
            story.append(Paragraph("Model Comparison", styles['Heading2']))
            cols = [c for c in ["model","accuracy","precision","recall","f1","roc_auc","balanced_accuracy","status"] if c in model_comparison.columns]
            data = [cols] + model_comparison[cols].round(4).astype(str).values.tolist()
            table = Table(data, repeatRows=1)
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1f4e79')),
                                       ('TEXTCOLOR',(0,0),(-1,0),colors.white),
                                       ('GRID',(0,0),(-1,-1),0.5,colors.grey),
                                       ('FONTSIZE',(0,0),(-1,-1),8),
                                       ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white, colors.HexColor('#f2f2f2')])]))
            story.append(table)
            story.append(Spacer(1, 12))
        if prediction:
            story.append(Paragraph("Applicant Prediction", styles['Heading2']))
            for k, v in prediction.items():
                if isinstance(v, (list, dict)):
                    continue
                story.append(Paragraph(f"<b>{k}</b>: {v}", styles['Normal']))
            if prediction.get("top_risk_factors"):
                story.append(Paragraph("Top Risk Factors", styles['Heading3']))
                items = [ListItem(Paragraph(str(x), styles['Normal'])) for x in prediction["top_risk_factors"][:8]]
                story.append(ListFlowable(items, bulletType='bullet'))
        story.append(Spacer(1, 12))
        story.append(Paragraph("<i>Disclaimer: This is a research/decision-support output, not an actual bank loan approval decision.</i>", styles['Normal']))
        doc.build(story)
        return out_path
    except Exception as e:
        # fallback
        txt = out_path.replace('.pdf', '.txt')
        with open(txt, 'w', encoding='utf-8') as f:
            f.write("Loan Risk Prediction - Project Report\n")
            f.write(f"Generated: {datetime.utcnow().isoformat()}Z\n\n")
            f.write("Dataset Summary\n")
            for k,v in summary.items(): f.write(f"- {k}: {v}\n")
            if model_comparison is not None and not model_comparison.empty:
                f.write("\nModel Comparison\n")
                f.write(model_comparison.to_string(index=False))
            if prediction:
                f.write("\n\nPrediction\n")
                for k,v in prediction.items():
                    if not isinstance(v,(list,dict)):
                        f.write(f"- {k}: {v}\n")
            f.write("\nDisclaimer: Research/decision-support only, not an actual bank loan approval decision.\n")
        return txt
