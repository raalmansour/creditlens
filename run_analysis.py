from pathlib import Path
from src.creditlens import run
from src.figures import create_figures

if __name__=="__main__":
    root=Path(__file__).resolve().parent
    summary=run(root)
    create_figures(root)
    print("CreditLens analysis completed")
    print("Records:", summary["raw_records"], "->", summary["clean_records"])
    print("Selected on validation AP:",summary["selected_model"])
    for row in summary["model_test_metrics"]:
        print(f"{row['model']:20s} AP={row['average_precision']:.3f} ROC-AUC={row['roc_auc']:.3f} Recall={row['recall']:.3f} Precision={row['precision']:.3f} F2={row['f2']:.3f}")
    print("Reports written to reports/; see README.md for interpretation.")
