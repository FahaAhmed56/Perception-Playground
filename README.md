# Perceptron Playground 🔴🔵 — can one straight line split them?

Place red and blue dots, press **▶ Train**, and watch a **perceptron** learn a line that separates them. The perceptron is the very first neural network (Rosenblatt, 1958). Then try the **🧩 XOR puzzle**: no straight line can separate it, so the perceptron never stops making mistakes. That limitation is exactly why modern neural networks need hidden layers.

![GUI](outputs/03_gui_solved.png)

## Play

Open **`web/index.html`** in any browser. There's no server and nothing to install. Pick 🔴 or 🔵, click to place dots, then press **▶ Train**. Dots with a dark ring are currently misclassified.

```bash
pip install -r requirements.txt
python perceptron.py   # → outputs/01_training.png, 02_difficulty.png, metrics.json
pytest -q              # 4 tests
```

## How it learns

```
guess = blue if w₁·x + w₂·y + b > 0, otherwise red
if the guess is wrong:   w += lr·(target − guess)·dot,   b += lr·(target − guess)
```

If **any** straight line can separate the colours, this simple rule is **guaranteed** to find one; that's the perceptron convergence theorem. If no such line exists, it keeps going forever.

## Results ("training" outputs)

![training](outputs/01_training.png)

| Dataset | Epochs | Accuracy | scikit-learn's Perceptron |
|---|---|---|---|
| Two separate clouds | **2** | **100%** | 100% |
| XOR (4 clusters in a checkerboard) | never finishes (100+) | **50%**, the same as guessing | 50% |

On XOR the mistakes jump around between 30 and 50 every epoch and never settle.

![difficulty](outputs/02_difficulty.png)

**Harder data (10 random datasets per gap):**
* Well-separated clouds are always solved in 2–3 epochs. As the clouds move closer, it takes longer: up to 269 epochs.
* **I checked every unfinished run with an exact test** (linear programming: does *any* separating line exist?):
  * Most were **impossible**, because the clouds overlapped.
  * **One run was possible but just too slow:** a line existed, but the gap was so thin that 1,000 epochs weren't enough.

  My first chart labelled every unfinished run "not separable". That was wrong, and the check caught it.
* **The browser can't run that exact test**, so it says "*probably* no straight line can split these dots" rather than claiming certainty.

![xor](outputs/04_gui_xor.png)

## Files

```
web/index.html   the whole app (one file)
perceptron.py    perceptron training, exact separability check, datasets, charts
tests/           4 tests (separable data, XOR, separability check, AND vs XOR gates)
```

MIT License
