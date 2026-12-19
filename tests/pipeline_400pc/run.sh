#!/usr/bin/env bash
# Smoke test of the whole Deep Potential pipeline, in one fit_all call:
#   flow training -> flow benchmarking -> sampling + DF gradients
#     -> potential training -> potential benchmarking
#
# The hyperparameters are very small (6 epochs, 32x2 networks, see options.json), so the
# fit itself is not meaningful. The test checks that every stage runs and writes its
# outputs. It takes about 5 minutes on one GPU. ../pipeline_400pc_long uses realistic settings.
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
    --basic-flow-benchmarking-n-samples 8192 \
    --basic-flow-benchmarking-fig-fmt png \
    --basic-flow-benchmarking-dir plots/df/members/flow_0 \
    --potential-training \
    --potential-ignore-nobs \
    --potential-mask $MASK \
    --basic-potential-benchmarking \
    --basic-potential-benchmarking-dir plots/potential/members/Phi_0

# Confirm each stage produced something.
echo
for f in models/df/flow/metadata.json \
         models/Phi/potential-metadata.json \
         data/df_gradients.h5 \
         plots/df/members/flow_0/flow_samples.npz \
         plots/potential/members/Phi_0/2d_rho_integrated.png; do
    [ -e "$f" ] && echo "ok       $f" || { echo "MISSING  $f"; exit 1; }
done
echo "ok       $(find plots -name '*.png' | wc -l) diagnostic plots"
