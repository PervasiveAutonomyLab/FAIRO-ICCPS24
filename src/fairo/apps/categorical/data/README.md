# Categorical transition data

The ICCPS’24 categorical (smart-education) experiments used subject-specific
Markov transition tables that were embedded inside Colab-exported Python
scripts.

**Original scripts** (for exact paper reproduction) live in:

```
archive/legacy/categorical/
  option1.py  option2.py  rr1.py  rr2.py  avg2.py  1dqn3in.py  1dqn4in.py
```

The cleaned package ships a **synthetic** offline simulator
(`fairo.apps.categorical.simulator`) so the repo runs without those tables.
To reproduce paper numbers, run the legacy scripts from `archive/legacy/categorical`
(or extract their pandas tables into CSV/JSON here in a future update).
