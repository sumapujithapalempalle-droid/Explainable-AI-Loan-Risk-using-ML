"""Model evaluation page."""
from __future__ import annotations
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def _plot_confusion(cm, title):
    fig, ax = plt.subplots(figsize=(4,3))
    cm = np.array(cm)
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    for (i,j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha='center', va='center')
    fig.tight_layout()
    return fig


def render():
    st.title("📊 Model Evaluation")
    ml = st.session_state.get("train_results")
    dl = st.session_state.get("dl_results")
    if not ml and not dl:
        st.info("Train models first.")
        return

    rows = []
    if ml:
        rows.extend(ml.get("results", []))
    if dl:
        rows.extend(dl.get("results", []))

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if not ok_rows:
        st.warning("No successful model results to display.")
        st.write(rows)
        return

    comp = pd.DataFrame([{k:v for k,v in r.items() if k not in ("confusion_matrix","roc_curve","y_pred","y_prob","loss_curve","val_loss_curve")} for r in rows])
    st.subheader("Comparison Table")
    st.dataframe(comp, use_container_width=True)

    # metrics chart
    st.subheader("Metric Comparison")
    plot_df = comp[comp["status"]=="ok"].set_index("model")[ ["accuracy","precision","recall","f1","balanced_accuracy"] ].fillna(0)
    st.bar_chart(plot_df)

    # ROC
    st.subheader("ROC Curves")
    fig, ax = plt.subplots(figsize=(6,4))
    has_roc = False
    for r in ok_rows:
        roc = r.get("roc_curve")
        if roc and roc.get("fpr") and roc.get("tpr"):
            ax.plot(roc["fpr"], roc["tpr"], label=f"{r['model']} (AUC={r.get('roc_auc',0):.3f})")
            has_roc = True
    ax.plot([0,1],[0,1],'--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves')
    if has_roc:
        ax.legend(fontsize=8)
    st.pyplot(fig)

    # confusion matrices
    st.subheader("Confusion Matrices")
    cols = st.columns(min(3, len(ok_rows)))
    for i, r in enumerate(ok_rows):
        with cols[i % len(cols)]:
            st.markdown(f"**{r['model']}**")
            st.pyplot(_plot_confusion(r["confusion_matrix"], r["model"]))

    # loss curves for DL
    for r in rows:
        if r.get("loss_curve"):
            st.subheader(f"Training Curve - {r['model']}")
            lc = pd.DataFrame({"loss": r["loss_curve"]})
            if r.get("val_loss_curve"):
                lc["val_loss"] = r["val_loss_curve"]
            st.line_chart(lc)

    st.markdown("---")
    st.caption("Model selection note: do not choose based on accuracy alone. For loan default detection, prioritize recall/false-negative behavior and review confusion matrices.")
