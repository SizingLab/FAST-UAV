# FEM wing structures (`fastuav.structures_fem.fixedwing`)

A finite-element alternative to the analytic wing sizing in
`fastuav.models.structures.wing`. The registered group
`fastuav.structures_fem.fixedwing` reuses the analytic tail and fuselage models
unchanged and swaps **only the wing** for an FE model that sizes it for **minimum
structural mass** under **bending-stress** and **buckling** constraints, driven by
the top-level MDO.

## Two wing models (`wing_model` option)

### `tube_spar_foam`
Tapered tubular spar (Euler-Bernoulli beam FEM) **plus** a foam-cored sandwich
skin that *shares* bending: the effective section stiffness is
`EI = E_spar·I_tube + E_skin·I_faces + E_foam·I_foam`, solved on the shared 1-D
bending backbone (`fe_core/beam_solver.py`). Outer-fibre stresses are recovered
for the spar and the faces, normalised by their allowables, and KS-aggregated.

### `wingbox_shell`
A true **shell + beam** wingbox: upper/lower skins, chordwise ribs and the webs of the two
spars are 4-node flat shell elements (`fe_core/shell_element.py`), and the four spar caps, at
the corners of the box, are spanwise beams (`fe_core/beam_element.py::BeamElement3D`).
Assembled, clamped at the root, and loaded by the spanwise lift (`fe_core/assembly.py`,
`wingbox/`). The von Mises stresses of the skins and webs and the axial stress of the caps
feed the KS constraint on strength; the buckling of the skins, caps and webs feeds another.

With `n_stiffeners` > 0, blade stiffeners run along the span under both skins, evenly
spaced between the spars. They are beams of the skin material, offset inside the box,
ten times higher than thick, and their mass is counted. Three buckling checks then
apply to the compressed skin: the skin between two blades, the blade alone, and the
whole panel between two ribs (`buckling.py::stiffened_panel_buckling_stress`), which
is what asks for blades high enough to hold the skin.

> **Shell formulation note.** The shells use a Q4 Mindlin–Reissner element with
> **selective reduced integration** (2×2 bending, 1-point shear), simpler than a MITC4
> and enough for the regular meshes of a wingbox; it stiffens on distorted ones. The membrane shear strain is taken at the centroid, so
> that the spar webs bend in their plane without locking, and the rotation about
> the normal (drilling) is tied to the in-plane rotation of the membrane, so that
> a rigid rotation costs no energy. The transverse shear of the plates includes the
> residual bending flexibility (MacNeal, 1978): with one element between two ribs, the
> skins would otherwise take up to half of the shear from the spar webs.

## Options (`fastuav.structures_fem.fixedwing`)

| option | default | meaning |
|---|---|---|
| `wing_model` | `tube_spar_foam` | `tube_spar_foam` or `wingbox_shell` |
| `n_elements` | 20 | beam elements (tube_spar_foam) |
| `n_span` | 10 | spanwise stations / **ribs** (wingbox_shell) |
| `n_chord` | 6 | chordwise shell panels (wingbox_shell) |
| `n_stiffeners` | 0 | blade stiffeners under each skin (wingbox_shell); `n_stiffeners + 1` has to divide `n_chord` |
| `ks_rho` | 100 | KS aggregation sharpness |
| `use_aero_vectors` | False | lift shape from the VLM `data:aerodynamics:wing:low_speed:{Y,CL,chord}_vector`, then required in the input file: no registered model computes them yet. The stations are centres of panels, the tip half a panel after the last one, and the shape is stretched to the span of the wing. Otherwise elliptical, whatever the taper |

## Variables

**Shared inputs (already in FAST-UAV):** `data:geometry:wing:{span,root:chord,
tip:chord,root:thickness,tip:thickness,surface}`, `mission:sizing:load_factor:ultimate`,
`optimization:variables:weight:mtow:guess`,
`data:weight:airframe:wing:{spar,skin,ribs}:density`. The density of the skin, per unit
of area, is that of the covering of the leading and trailing edges (0.2 kg/m² for a
film); the skin of the box uses the density of its material, below.

**New inputs to add to the source XML** (example values):

| variable | example | units |
|---|---|---|
| `data:structures:wing:spar:material:E` | 70e9 | Pa |
| `data:structures:wing:spar:material:stress:max` | 600e6 | Pa |
| `data:structures:wing:skin:material:E` | 70e9 | Pa |
| `data:structures:wing:skin:material:stress:max` | 300e6 | Pa |
| `data:structures:wing:skin:material:density` | 1600 | kg/m³ |
| `data:structures:wing:spar:cap_fixity`  (wingbox_shell, optional) | 1 | - |
| `data:structures:wing:foam:E`  (tube_spar_foam) | 30e6 | Pa |
| `data:structures:wing:foam:density`  (tube_spar_foam) | 60 | kg/m³ |

**Design variables (top-level MDO):**
- `wingbox_shell`: `data:structures:wing:skin:thickness:{root,tip}`,
  `data:structures:wing:spar:cap_area:{root,tip}`,
  `data:structures:wing:spar:web_thickness:{root,tip}`,
  `data:structures:wing:ribs:thickness`, and with stiffeners
  `data:structures:wing:stiffeners:height:{root,tip}`.
- `tube_spar_foam`: `data:structures:wing:spar:diameter:outer:{root,tip}`,
  `data:structures:wing:spar:wall:thickness:{root,tip}`,
  `data:structures:wing:skin:face:thickness`.

**Constraints:** `data:constraints:structures:wing:failure_margin <= 0`
(KS stress utilisation − 1) and `data:constraints:structures:wing:buckling_margin <= 0`
(KS buckling utilisation − 1). **Objective:** `data:weight:airframe:wing:mass`
(minimised directly, or indirectly via MTOW/endurance).

**Diagnostic outputs:** `data:weight:airframe:wing:{box:mass,edges:mass,spar:mass,
skin:mass,stiffeners:mass,ribs:mass,foam:mass}`, `data:loads:wing:{sigma_max,w_tip}`.
Along the span: the deflection `data:loads:wing:w_nodes` and the utilisations
`data:loads:wing:strength` and `data:loads:wing:buckling:{skin,stiffeners,panel,caps,webs}`
(wingbox) or `{tube,face}` (tube), 1 when the allowable is reached. `wing_structure_plot` draws them with the
geometry and the masses.

## Selecting it in a config

```yaml
structures:
    id: fastuav.structures_fem.fixedwing
    wing_model: "wingbox_shell"   # or "tube_spar_foam"
    n_span: 10
    n_chord: 6
    n_stiffeners: 2
```

See `notebooks/data/configurations/fixedwing_mdo_VLM_fem_{tubespar,wingbox}.yaml` for
full MDO examples (structural design variables and constraints already wired).
Running the full MDO requires the source XML to include the new material inputs
above.

## Verification status

Validated against analytical/closed-form references (pure-NumPy cores):

- 2-D beam: cantilever `w_tip = qL⁴/8EI` to ~1e-12.
- `BeamElement3D`: `PL³/3EI` and torsion `TL/GJ` exact; transform orthonormal.
- Shell: cantilever bending vs `PL³/3EI` to 0.1% without Poisson effect; membrane
  tension to 1% with exact centroid stress.
- **Wingbox vs equivalent-EI beam: tip deflection within 6%** (tapered 5 m wing,
  10 bays), with and without stiffeners.
- Stiffened panel: critical stress within 4% above a finite-strip analysis with discrete
  blades, and up to 18% below it, for 1 to 5 blades on 15 kg and 300 kg wings.
- Spar webs: they carry the applied shear within 4% out of the end bays, for 5 to 20 bays.
- Rectangular wings of both models: masses equal to their closed form, buckling utilisations
  within 8% (wingbox, inner half of the span) and 1% (tube) of beam theory.
- Load model: half-span lift integral equals `n_ult·MTOW·g/2` exactly.
- FAST-OAD registry discovery + config build/run confirmed for both models.

## Load case

One symmetric pull-up at `mission:sizing:load_factor:ultimate`, for the strength and for the
buckling. It is an **ultimate** factor, 1.5 times the limit one: STANAG 4703 (light UAS, up
to 150 kg) asks for limit manoeuvres of 3.8 and -1.5, i.e. 5.7 here, and 14 CFR 23.337 (2011)
for the same 3.8 up to about 1870 kg. The two FEM examples use 5.7. The example of the
analytic model keeps 3.0: do not compare its wing mass with theirs.

- The factor depends on the mission: a lift of 3.8 times the weight takes 1.95 times the
  stall speed, so that a slower or gentler aircraft may justify less.
- Negative manoeuvres are covered: both models have the same upper and lower skins.
- Gusts are not computed. The limit factor to compare with 3.8 is the smaller of the gust
  formula (14 CFR 23.341) and of the stall limit `(V / V_stall)²`, a cap that these texts
  do not state for the gusts. Beyond about 1.7 times the stall speed (1.95, less a margin of
  25% on the lift for the overshoot of the stall in a gust), check it and raise the input if
  needed.
- The elliptic lift ignores the taper: a rectangular wing carries more lift outboard.
- Not covered: torsion (the lift is spread evenly over the section) and divergence, inertia
  relief of the wing mass (conservative), landing, launch, handling, masses on the wing.

## Known limitations / scope

- The leading and trailing edges, half of the chord, carry no load and only weigh their
  covering, as the skin of the analytic model does.
- `wingbox_shell` places a rib at **every** spanwise station, so the rib count
  equals `n_span + 1`. It is a sizing choice, not only a mesh one: the caps buckle
  as isolated columns between two ribs, the stiffened panels buckle between them, and
  more ribs give a lighter wing. The ribs are assumed rigid enough to hold the skin.
  Do not compare numbers of stiffeners at a single `n_span`.
- The buckling of the caps as isolated columns drives the mass of the wingbox, and most of
  its fall with the number of ribs. It is probably conservative: the skin and the web hold
  the caps between two ribs. Without it, the wing of the example goes from 2200 to 1932 g,
  its aspect ratio from 15.2 to 20 (upper bound) and the endurance from 188 to 214 min.
  `data:structures:wing:spar:cap_fixity` scales the critical stress of the caps: 1 by
  default, for caps pinned at the ribs, up to 4 to stand for that support (as much as twice
  the ribs, for the caps only). It is an assumption to state with a result, not a design
  variable: an optimiser would send it to its upper bound.
- The ribs of the example weigh 160 kg/m³ with the stiffness of the skin, hence next to
  nothing (7 g).
- `tube_spar_foam` may size a wing without a real tube: in the example, the tube ends at its
  lower bounds (95 g out of 2760 g) and the skins carry the bending. At the same geometry, a
  tube of 45 mm gives the same mass within 3 g: start the optimisation from both.
- The bounds of the design variables in the examples suit 15 kg. The stiffeners already need
  more than theirs at 50 kg: widen them before going up in MTOW.
- The box and the foam have the maximum thickness of the airfoil from 15 to 65% of the chord,
  where a 4-digit NACA has 89 and 68% of it at the ends. This flatters the wingbox and
  makes the foam heavier.
- The stiffeners are an idealisation for small wings: at 15 kg the blades come out about
  7 mm high and 0.7 mm thick, where a sandwich skin would be more usual.
- Buckling uses closed-form allowables, not an eigenvalue analysis, on isotropic skins and
  without knockdown for the stiffened panels.
- Linear small-deflection static analysis.
- Shells are SRI-Q4 (see note above); single-element spurious shear modes are
  benign in constrained meshes (confirmed by the cantilever/wingbox checks).
