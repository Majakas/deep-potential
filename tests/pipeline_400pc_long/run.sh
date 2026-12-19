#!/usr/bin/env bash
# Full Deep Potential pipeline on the 400 pc dataset, with realistic hyperparameters.
#
# One fit_all call runs every stage in order:
#   flow training -> flow benchmarking -> sampling + DF gradients
#     -> potential training -> potential benchmarking
#
# Unlike ../pipeline_400pc (6 epochs, toy networks, ~3 min), this uses 700 flow
# epochs and 140 potential epochs on width-64 depth-4 networks, so the result is
# meant to be looked at. Expect hours, not minutes.
#
# Run it from this directory -- outputs land here:
#   models/df/flow/   models/Phi/   data/df_gradients.h5   plots/{df,potential}/members/
#
# See README.md for how to run it.

set -e

DATA=../data/data_400pc_lite.h5
MASK=../data/mask_sph_400pc.h5

python -m deeppot.fit_all \
    --input $DATA \
    --params options.json \
    --flow-training \
    --flow-sampling \
    --basic-flow-benchmarking \
    --basic-flow-benchmarking-fig-fmt png \
    --basic-flow-benchmarking-dir plots/df/members/flow_0 \
    --potential-training \
    --potential-ignore-nobs \
    --potential-mask $MASK \
    --basic-potential-benchmarking \
    --basic-potential-benchmarking-dir plots/potential/members/Phi_0
