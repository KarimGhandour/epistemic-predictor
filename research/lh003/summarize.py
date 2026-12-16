import numpy as np
from bench import names, out, worlds
from scipy.stats import ttest_1samp

tests = []
for w, world in enumerate(worlds):
    for k in [26, 128]:
        d = np.load(out / f"score{w}-{k}.npz")
        print(world, k, *d.files)
        for i, name in enumerate(names):
            print(name, *[round(d[key][i].mean(), 6) for key in d.files])
        if not w and k == 26:
            for key, i in [("kl", 0), ("kl", 9), ("log", 9)]:
                diff = d[key][i] - d[key][1]
                test = ttest_1samp(diff, 0)
                tests.append(test.pvalue)
                print(key, i, diff.mean(), test.confidence_interval(), test.pvalue)
order = np.argsort(tests)
print(
    "Holm",
    np.minimum(1, np.maximum.accumulate(np.array(tests)[order] * [3, 2, 1]))[np.argsort(order)],
)
