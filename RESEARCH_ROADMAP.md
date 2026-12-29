[Neural Learning Lab](README.md)

# Which result should be tested next?

## 1. Separate transfer from extra capacity

The [rotation experiment](05-latent-transformations/rotation-transfer/) is the strongest starting point because the same examples were scored under multiple operators. The current matrix has 576 parameters per angle and an offset has 24.

Freeze one encoder per seed and compare a rank-one update to the identity with a parameter-matched alternative. Hold out complete characters as well as angles. Report foreground IoU, upright reconstruction and the error after four quarter turns. If the advantage disappears under matched budgets, capacity becomes a stronger explanation.

## 2. Separate information in parameters from information in samples

Repeat the [posterior audit](05-latent-transformations/posterior-audit/) across splits. Give a classifier one, two, four or eight draws from the same posterior. Measure digit accuracy alongside rotation accuracy. An advantage that emerges only after repeated draws would narrow the original interpretation.

## 3. Test a shared part directly

Use the [shortcut control](04-hierarchical-representations/context-shortcuts/) to construct a factorial benchmark with a held-out part combination. Change the represented loop while keeping pose constant. Score both the requested change and preservation of the rest of the image. Compare against an equally sized conditional decoder.

[Longer-term proposals](research-proposals/) include other directions for training efficiency.
