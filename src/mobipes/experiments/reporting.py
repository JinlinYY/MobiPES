"""CSV output and energy error metrics."""
import csv


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(pred,truth):
    err=pred-truth
    return dict(mae=float(err.abs().mean()),rmse=float(err.square().mean().sqrt()),
                r2=float(1-err.square().sum()/(truth-truth.mean()).square().sum()))
