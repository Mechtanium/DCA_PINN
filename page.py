"""The DCA_PINN app page: a perdlit page over `train`.

Launch this workflow as an app on PERD and visitors see this page: generate
declines from a decline model (or connect a rate history), set the training
parameters, press Train, and watch the network's weights settle on the
model behind the data.
"""

import json

import perdlit as pl

from histories import RATES, from_records, rates_in, to_records
from workflow import DECLINE_MODELS, synthetic_declines, train

NAMES = {
    "exponential": "Exponential",
    "harmonic": "Harmonic",
    "hyperbolic": "Hyperbolic",
    "weibull": "Weibull",
    "power_law_exponential": "Power-law exponential",
}
COLUMNS = ["t", "q", "Di", "b", "Dinf", "n", "T"]
SYNTHETIC, OWN = "Synthetic decline", "Your own rates"
#: The page holds the whole history to draw it, so its size is limited.
MAX_RECORDS = 200_000

pl.title("DCA PINN")
pl.markdown(
    "A physics-informed Transformer for **decline-curve analysis**. It learns the rate "
    "decline `q(t)` of a few wells and identifies the decline model behind it: five "
    "residuals (exponential, harmonic, hyperbolic, Weibull and power-law exponential) "
    "carry learnt weights, and training drives the weight of the generating model to 1."
)

# ── Data ────────────────────────────────────────────────────────────────
with pl.sidebar:
    pl.header("Data")
    source = pl.radio("Source", [SYNTHETIC, OWN])
    history = None
    if source == SYNTHETIC:
        choice = pl.selectbox("Decline model", ["Random"] + [NAMES[m] for m in DECLINE_MODELS])
        wells = pl.selectbox("Wells", [1, 2, 4, 8], index=2)
        steps = pl.slider("Time steps per well", 20, 500, 50, step=10)
        noise = pl.slider("Noise (% of the rate)", 0.0, 5.0, 0.0, step=0.5)
        seed = pl.number_input("Random seed", 0, 9999, 7)
    else:
        history = pl.get_data(
            "Rate history",
            type="production-data",
            key="history",
            help="Production data with the rates of a few wells",
        )
        offered = rates_in(history.columns) if history is not None else []
        rate = pl.selectbox("Rate", offered, key="rate") if len(offered) > 1 else (offered or ["oil_rate"])[0]
        if len(offered) > 1:
            pl.caption(f"The decline is fitted to the {RATES[rate].lower()}.")

    pl.header("Training")
    epochs = pl.number_input("Epochs", 1, 5000, 100)
    learning_rate = pl.number_input("Learning rate", 1e-5, 1.0, 0.001, step=0.0005)
    report_every = pl.number_input("Report every N epochs", 1, 500, 5)
    with pl.expander("Model"):
        d_model = pl.selectbox("d_model", [32, 64], index=1)
        num_layers = pl.slider("Encoder layers", 1, 4, 2)
        num_heads = pl.selectbox("Attention heads", [2, 4, 8], index=1)
        lambda_pde = pl.slider("Physics weight λ_pde", 0.0, 5.0, 1.0, step=0.1)


def read_history(data, rate):
    """``(names, rows, notes, problem)`` of a connected file. The problem is for its owner, or None."""
    if len(data) > MAX_RECORDS:
        return [], [], [], f"It holds {len(data):,} records, and the page takes {MAX_RECORDS:,} at most."
    try:
        return *from_records(data.records(), rate), None
    except ValueError as exc:
        return [], [], [], str(exc)


names, true_model, rows, notes, problem = [], None, [], [], None
if source == SYNTHETIC:
    model = None if choice == "Random" else DECLINE_MODELS[[NAMES[m] for m in DECLINE_MODELS].index(choice)]
    true_model, rows = synthetic_declines(model, wells=wells, steps=steps, noise=noise / 100, seed=seed)
    names = [f"well {w + 1}" for w in range(wells)]
elif history is not None:
    # Read once per chosen file, not on every rerun of the page.
    read = pl.session_state.get("read")
    if read is None or read[0] is not history or read[1] != rate:
        read = pl.session_state["read"] = (history, rate, *read_history(history, rate))
    _, _, names, rows, notes, problem = read
wells = len(names)

# ── Preview ────────────────────────────────────────────────────────────
pl.subheader("Data")
if problem:
    pl.markdown(f"**{history.name} cannot be used.** {problem}")
elif source == OWN and history is None:
    pl.markdown("Choose a file with **Rate history** on the left. The synthetic decline has a button for an example file.")
left, right = pl.columns([2, 1])
with left:
    # One line per well, against its own times. Row i is step i // wells of well i % wells.
    points = {}
    for i, row in enumerate(rows):
        points.setdefault(row[0], [row[0]] + [None] * wells)[1 + i % wells] = row[1]
    table = [points[t] for t in sorted(points)]
    pl.line_chart(
        table,
        x=0,
        y=list(range(1, wells + 1)) or 1,
        labels=["t", "q"] if history is None else ["days", history.unit(rate)],
        legend=names,
        height=260,
        key="data",
    )
with right:
    pl.metric("True model", NAMES[true_model] if true_model else "unknown")
    pl.metric("Wells", wells)
    pl.metric("Time steps", len(rows) // wells if wells else 0)
    for note in notes:
        pl.caption(note)
    if source == SYNTHETIC:
        pl.download(
            "Save as an example file",
            lambda: json.dumps(to_records(rows, wells), indent=1).encode(),
            filename="rate-history.json",
            mime="application/json",
            key="example",
        )

with pl.expander("First rows"):
    pl.dataframe([dict(zip(COLUMNS, r)) for r in rows[:20]], height=260)

# ── Train ──────────────────────────────────────────────────────────────
pl.subheader("Training")
run = pl.button(
    "Train",
    callable=train,
    args=[rows, wells, epochs],
    disabled=not rows,
    kwargs={
        "learning_rate": learning_rate,
        "report_every": report_every,
        "d_model": d_model,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "lambda_pde": lambda_pde,
    },
    help="Runs `train` as a job on this workspace; outputs stream in below.",
)

m1, m2, m3, m4 = pl.columns(4)
with m1:
    pl.metric("Identified model", run, field=2)
with m2:
    pl.metric("True model", NAMES[true_model] if true_model else "unknown")
with m3:
    if true_model:
        pl.metric("Weight of the true model", run, field=3 + DECLINE_MODELS.index(true_model), fmt=".3f")
    else:
        pl.metric("Latest loss", run, field=1, fmt=".4g")
with m4:
    pl.progress(run, total=epochs, field=0)
pl.write(run)

pl.line_chart(
    run,
    x=0,
    y=[3, 4, 5, 6, 7],
    labels=["epoch", "weight"],
    legend=[NAMES[m] for m in DECLINE_MODELS],
    height=300,
)
pl.caption(
    "The weights stay uniform for the first third of the epochs while the five models fit "
    "their parameters, then move towards the model whose curve fits the rates best."
)
pl.line_chart(run, x=0, y=1, labels=["epoch", "loss"], y_scale="log", height=260)
