# ruff: noqa: E501  (verbatim pack text, one entry per line)
"""The gen20b-s17 KIC-9 pack's 19 claim / observation pairs (team review,
2026-10-13; runs/gen20b-s17-kic9/gen20b-s17.causal-graph/gold-graph.json,
claim ids, `evidence[id].observation`): the calibration set of the
observation-overlap screen (qc.observation_overlap). v12 / v31 is the
reviewed restatement — the same plate collection, the same regularity."""

KIC9_HYPOTHESIS = ("The anomalous dimming of star KIC-9 is caused by an "
                   "orbiting dust cloud")
KIC9_WORLD = ("An observatory team debates whether a star's strange flickering "
              "is a real phenomenon or a detector artifact.")

KIC9_CLAIMS = {
    'v0': 'The anomalous dimming of star KIC-9 is caused by an orbiting dust cloud',
    'v1': "KIC-9's long-wavelength spectral energy distribution carries a thermal continuum component radiating near a thousandth of the stellar luminosity, vastly exceeding bare-photosphere emission.",
    'v2': 'A collisional cascade around KIC-9 sustains a fragment swarm whose geometric cross-section is replenished faster than radiation pressure drains it.',
    'v3': 'A submillimetre interferometric map of KIC-9 resolves its continuum into a clumpy structure with surface brightness peaked at one position angle.',
    'v4': "Micron-scale grains around KIC-9 present a combined emitting area exceeding one hundred times the star's own projected disc.",
    'v5': "The grain size distribution across KIC-9's circumstellar solids follows a steep collisional-equilibrium power law down to the radiation-blowout size.",
    'v6': "Rolling-band amplifier noise recurred on the photometer channel carrying KIC-9's aperture throughout the season of the recorded dimming.",
    'v7': "The hundreds of stars read through KIC-9's amplifier chain share no common-mode flux residual in the module's ensemble systematics vector.",
    'v8': "KIC-9's dimming is present at full fractional depth in the photometer module's uncalibrated per-pixel raw counts.",
    'v9': "Independent reimplementations of the ensemble systematics vector's sigma-clipping and normalisation convention recover an injected common-mode flux term with its sign inverted.",
    'v10': "KIC-9's flux deficit appears at matching fractional amplitude in the photometer module's collateral smear and virtual-background readout rows.",
    'v11': 'KIC-9 follows a near-circular galactic orbit that keeps the star inside a single quiescent inter-arm corridor for every revolution.',
    'v12': 'The Bellamy photographic plate collection shows KIC-9 fading to comparable depth on a repeating interval across the past century.',
    'v13': 'A field star passed within a tenth of a parsec of KIC-9 at some point in the last ten thousand years.',
    'v14': "KIC-9's galactocentric radius coincides with the corotation circle of the Caldrith spiral pattern, where arm and stellar angular speeds match.",
    'v15': 'The Vannes stellar census applies one uniform faint-dwarf completeness correction, fixed at its magnitude limit, to every sightline regardless of the volume sampled.',
    'v16': "KIC-9's stellar rotation axis is inclined within ten degrees of the line of sight from Earth.",
    'v17': "The sky-projected tracks of KIC-9's circumstellar solids stay beyond the stellar limb at every phase of their orbits.",
    'v18': "KIC-9's circumstellar solids are confined to a single plane lying within three degrees of the star's equatorial plane.",
    'v19': "KIC-9 formed within the Orreth cloud's dense natal filament, whose long axis points very nearly along the line of sight from Earth.",
}

KIC9_OBSERVATIONS = {
    'v1': "The Harrowby far-infrared photometer's calibrated fluxes for the star, stacked over every band and epoch, sit at the predicted bare-photosphere level within its noise.",
    'v2': "The Ashgrove hypervelocity impact-chamber fragment-yield calibration, applied at the swarm's measured encounter speeds, puts small-grain production far beneath blowout removal rates.",
    'v3': 'Long-baseline submillimetre continuum imaging of KIC-9, reaching well below the expected clump contrast, returns a smooth round source with no azimuthal brightness maximum.',
    'v4': 'The Vestry polarimeter records a high degree of linear polarisation across the system, at the level a vast illuminated scattering area yields.',
    'v5': "The Halloway mid-infrared spectrograph's silicate feature profile for the star comes out sharply peaked rather than broad and rounded.",
    'v6': "The photometer's weekly engineering housekeeping log carries a flag for banded gain oscillation on that readout channel's amplifier in every check of that season.",
    'v7': "A cross-correlation audit of the module's ensemble systematics vector against each star on that amplifier chain returns coefficients scattered about zero.",
    'v8': "A pixel-level refetch of the module's archived raw cadence frames puts the dip's fractional depth at well under the calibrated light curve's value.",
    'v9': 'A line-by-line read of the published normalisation note shows its residual-mean subtraction step written with the mean already negated.',
    'v10': "The module's collateral telemetry for those cadences was retrieved intact from the archive and carries a shallow dip in the smear rows.",
    'v11': "The Dunmore astrometric catalogue's proper motion and parallax for KIC-9, combined with its radial velocity, give a space motion almost exactly matching local circular rotation.",
    'v12': "A densitometer re-scan of KIC-9's image on every dated plate in the Bellamy collection yields faint points clustering at regular spacings in the epoch sequence.",
    'v13': "The Pellory flyby register's backward orbit integration of every catalogued neighbour within fifty parsecs lists no close perihelion with the star in that interval.",
    'v14': "The Ilbery pattern-speed analysis of the Caldrith spiral places its corotation circle several hundred parsecs inward of the star's measured orbital radius.",
    'v15': "An independent recount of recovered faint dwarfs in the Vannes stellar census's deep overlap fields shows its corrected counts drifting systematically with sampled volume.",
    'v16': "The Thornbury asteroseismic analysis of the star's oscillation spectrum resolves rotationally split multiplets whose central components dominate strongly over their sidelobes.",
    'v17': "The Redmire high-cadence radial-velocity series, spanning each recorded flux deficit, shows the star's line profiles undistorted throughout, within its sensitivity.",
    'v18': "The Lanmere adaptive-optics scattered-light image of KIC-9, once deconvolved, resolves a vertical brightness extent many times the instrument's point-spread width.",
    'v19': "The Marchmont molecular-line survey maps the Orreth cloud's dense natal filament as subtending a very small sky angle while showing a large end-to-end velocity spread.",
}
