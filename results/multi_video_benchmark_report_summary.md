# UNLET-ADAS Multi-Video & 6-Module Benchmark Report

- **Scenarios Passed:** `4 / 5 (80.0%)`
- **Mean Operational Video Score:** `90.5%`
- **Combined 6-Module System Score:** `86.4%`
- **Timestamp:** `2026-12-10 23:58:37`

| Scenario | Status | Op. Score | Lum Change | Sharpness Ratio | Vehicle Detection | Lane Continuity (Enh) | Depth Grad |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| 1 Night Highway | **PASS** | 98.9% | 0.0456 -> 0.1809 (+296.5%) | 5.06x | Raw=0, Enh=0 | 100.0% | 0.0207 |
| 2 Urban Traffic Lowlight | **CONDITIONAL** | 78.4% | 0.0576 -> 0.381 (+561.0%) | 27.469x | Recall 40.9% -> **50.0%** | 55.0% | 0.015 |
| 3 Adverse Weather Glare | **PASS** | 98.9% | 0.078 -> 0.3346 (+328.7%) | 1.057x | Raw=0, Enh=0 | 100.0% | 0.025 |
| 4 Indian Street Hazards | **PASS** | 88.3% | 0.3006 -> 0.3204 (+6.6%) | 1.159x | Raw=10, Enh=10 | 100.0% | 0.0177 |
| 5 Day Dusk Transition | **PASS** | 88.1% | 0.2536 -> 0.3901 (+53.8%) | 1.607x | Raw=18, Enh=16 | 5.0% | 0.0171 |
