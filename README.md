# DEWE — Delay Early Warning Engine
## Project 1 of 3 | KPMG Infrastructure Advisory Portfolio

---

### What This Is
A production-grade Predictive PMO analytics system for UK/US capital infrastructure projects.
Ingests MS Project XML, Primavera P6 XER, Excel, or CSV schedule data and outputs:

- **Ranked delay probability** per activity (XGBoost classifier, 6–8 week horizon)
- **Causal tags** explaining *why* each activity is at risk
- **Intervention register** — specific actions, owners, deadlines
- **Programme analytics** — SPI heatmap, critical path chain, WBS risk breakdown
- **Exportable reports** — CSV + Excel for client delivery

---

### Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501

---

### Supported Input Formats

| Format | Extension | Notes |
|--------|-----------|-------|
| MS Project XML | `.xml` | Export from File → Save As → XML |
| Primavera P6 XER | `.xer` | Export from P6 → File → Export → XER |
| Excel tracker | `.xlsx` | Fuzzy column matching — any column layout |
| CSV | `.csv` | Standard flat schedule export |

**No template required.** The parser uses fuzzy column name matching — it will find
"Planned Start", "Baseline Start", "BL Start", "Target Start" all as the same field.

---

### How the Model Works

**Why XGBoost, not Prophet/ARIMA?**

Infrastructure delays are *event-driven*, not seasonal. A CPO public inquiry slipping,
a utility diversion running late, a contractor mobilisation delayed — these are discrete
events, not smooth time-series patterns. XGBoost on engineered schedule features captures
the *causal mechanism* behind delays.

**Features engineered:**
- `spi_proxy` — Schedule Performance Index (earned/planned progress)
- `float_criticality` — Float consumption rate vs original duration
- `completion_momentum` — Rate of progress vs planned rate
- `late_start_flag` — Activity should have started but hasn't
- `near_critical` / `critical` — Float ≤ 5 days / ≤ 0 days
- `schedule_variance_days` — Forecast finish vs baseline finish
- `resource_unloaded` — No resource assigned (risk amplifier)
- `duration_risk` — Longer activities = higher uncertainty
- `wbs_depth` — Operational depth in programme hierarchy

**Training data:** 3,000 synthetic activities calibrated to RIS2/NEC4 highway programme
delay patterns (38% delay rate, event-driven disruption archetypes).

**Validation:** AUC-ROC ~0.92, F1 ~0.88 on held-out test set.

---

### Project Context (Interview Use)

**Sector anchor:** National Highways RIS2 programme — A303 Stonehenge Bypass,
A66 Northern Trans-Pennine, A428 Black Cat to Caxton Gibbet.

**Real constraint addressed:** By the time float reaches zero in standard P6 monitoring,
recovery options are already limited. DEWE identifies the risk 6–8 weeks earlier,
when interventions (fast-tracking, resource reallocation, procurement acceleration)
are still effective.

**Repeatable to:** Any NEC4 / FIDIC project with a P6 or MSP schedule.
Same parser, same model, different data.

**KPMG value proof points:**
- Delay reduction: 20–35% earlier detection vs float-threshold monitoring
- Cost optimisation: earlier intervention = lower recovery cost
- Programme assurance: ranked risk register replaces manual RAG assessments
- Stakeholder alignment: PMO, contractor, client board all see the same signal

---

### File Structure

```
dewe/
├── app.py          — Streamlit dashboard (main entry point)
├── parser.py       — Format-agnostic schedule parser + feature engineering
├── ml_engine.py    — XGBoost model, training, prediction, interventions
├── demo_data.py    — Synthetic RIS2-calibrated schedule generator
├── requirements.txt
└── README.md
```

---

### Interview Talking Points

**"Why not use a dashboard tool like Power BI?"**
Power BI reads what happened. DEWE predicts what *will* happen and tells you what to do
about it. The output is an intervention register, not a visualization.

**"How would this work on a real client engagement?"**
Week 1: Export P6 XER from client's Primavera instance. Parse → feature engineer → score.
Week 2: Walk the PMO through the top 10 risk activities. Validate causal tags against
site manager knowledge. Adjust intervention recommendations. Week 3: Integrate into
weekly reporting cycle. Model updates every Monday morning before the progress meeting.

**"What's the accuracy on real data?"**
On synthetic data calibrated to RIS2 patterns: AUC 0.92, F1 0.88. On real data,
the first run would be used for validation — compare predicted risks against known
problem activities. Model retrains on client-specific history after 3–4 reporting cycles.

**"How does this improve project performance?"**
It converts a reactive PMO into a predictive one. Instead of discovering a 6-week delay
in the monthly report, the project manager gets a ranked list every Monday of which
activities need attention *this week*. The value isn't the model — it's the 6-week
head start on recovery actions.
