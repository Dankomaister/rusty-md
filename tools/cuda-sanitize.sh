#!/usr/bin/env bash
# Run focused checks against the same library and executable as the timed build.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 3 || ! $1 =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 DEVICE RELEASE NEW_DIRECTORY [synccheck racecheck initcheck memcheck]" >&2
    exit 1
fi
export RMD_CUDA_REQUIRED=$1
release=$(realpath -e "$2")
dir=$3
shift 3
if [[ $# -eq 0 ]]; then set -- synccheck racecheck initcheck memcheck; fi
export PATH="${CUDA_TOOLKIT_PATH:-/usr/local/cuda}/bin:$PATH"
unset RMD_DT_FS RMD_CUDA_PRECISION
if [[ -f $release/rusty_md.cubin ]]; then export CUDA_DISABLE_PTX_JIT=1; fi
if [[ -n ${RMD_SUPPLIED:-} ]]; then
    export RMD_INPUTS=assets
    metal=FeC_set_5
else
    export RMD_INPUTS=tests/fixtures/synthetic
    metal=FeC
fi

test -x "$release/rmd-bench"
command -v compute-sanitizer
mkdir "$dir"
mkdir "$dir/tests"
export CARGO_MANIFEST_DIR="$PWD"
for name in device shapes nep pairs rdf temperature spatial_protocol protocol; do
    env "CARGO_BIN_EXE_rusty-md=$release/rusty-md" "CARGO_BIN_EXE_rmd-bench=$release/rmd-bench" \
        rustc +1.99.1 --edition 2024 -O --cfg 'feature="cuda"' --test \
        -C debuginfo=line-tables-only -Dwarnings -L "dependency=$release/deps" \
        --extern "rusty_md=$release/librusty_md.rlib" "tests/$name.rs" -o "$dir/tests/$name"
done
sha256sum "$dir"/tests/* "$release"/{rmd-bench,librusty_md.rlib} >"$dir/binaries.sha256"

exercise() {
    local key=$dir/$tool-$1
    shift
    local cmd=(compute-sanitizer --tool "$tool" --error-exitcode 7 --target-processes application-only
               "${extra[@]}" --log-file "$key.log" "$@")
    echo "$key"
    printf '%q ' "${cmd[@]}" >"$key.command"
    "${cmd[@]}" >"$key.out" 2>"$key.err" || {
        cat "$key.err" "$key.log" >&2
        tail -n 10 "$key.out" >&2
        return 1
    }
    if [[ $tool == racecheck ]]; then
        grep 'RACECHECK SUMMARY: 0 hazards' "$key.log"
    else
        grep 'ERROR SUMMARY: 0 errors' "$key.log"
    fi
}

checked_test() {
    local name=$1-$2${3:+-$3}
    exercise "$name" "$dir/tests/$1" --test-threads=1 --exact "$2" --nocapture
    grep 'test result: ok. 1 passed' "$dir/$tool-$name.out"
}

trajectory() {
    exercise "$1" "$release/rmd-bench" "$2" "cuda:$RMD_CUDA_REQUIRED" 1 11 1 3 "$3" "$4" full:10
}

for tool in "$@"; do
    case "$tool" in
        memcheck) extra=(--padding 1048576 --leak-check full) ;;
        initcheck) extra=(--initcheck-address-space all) ;;
        racecheck|synccheck) extra=() ;;
        *) echo "Unknown tool $tool" >&2; exit 1 ;;
    esac
    export RMD_CUDA_PRECISION=mixed
    for fit in "$metal" C FeCH NiBN YC; do
        trajectory "$fit" "nep:$fit" nhc 0.6
    done
    trajectory lj lj:orthorhombic/Ar_500 nve 0
    trajectory morse morse:orthorhombic/Ar_500 svr 0.6
    checked_test temperature cuda_temperature_program_preserves_operands_and_guards_across_warp_loads
    checked_test protocol cuda_scalar_ranges_keep_the_first_error_and_last_complete_row
    checked_test protocol cuda_repeated_samples_follow_controller_changes_and_edits
    checked_test spatial_protocol cuda_force_maximum_respects_guards_scopes_and_late_lanes
    checked_test rdf rdf_failure_in_one_bin_does_not_change_the_other_bins
    checked_test rdf indexed_rdf_preserves_shells_after_reordering_and_edits
    checked_test device cuda_energy_only_finish_matches_full_observations
    checked_test device queued_steps_resume_once_after_list_growth
    checked_test device cuda_deferred_thermostats_resume_inside_a_batch
    checked_test device cuda_sample_callbacks_stop_at_the_last_successful_step
    checked_test device cuda_edits_cross_the_single_block_drift_limit
    if [[ $tool == memcheck || $tool == initcheck ]]; then
        checked_test device shared_pair_screen_recovers_shift_residuals_and_retries_collisions
        checked_test device periodic_masks_keep_distant_partners_and_closed_ties
        RMD_CUDA_PRECISION=fp64 checked_test nep unbuffered_nep_edits_cross_the_slab_threshold
        checked_test spatial_protocol force_magnitudes_survive_extreme_squares_in_masks_expressions_and_reductions
        checked_test rdf failed_rdf_normalization_preserves_the_published_sample_and_history
        checked_test rdf diagonal_image_corners_keep_ties_and_replay_only_ambiguous_bins
        checked_test pairs pair_rows_follow_population_and_stride_changes
    fi
    checked_test shapes cuda_mixed_blocks_and_fp64_limits
    checked_test shapes cuda_projection_storage_can_grow_without_a_longer_neighbor_row mixed
    export RMD_CUDA_PRECISION=fp64
    checked_test shapes cuda_projection_storage_can_grow_without_a_longer_neighbor_row fp64
    checked_test shapes cuda_radial_transforms_keep_angular_offsets_across_edits
    for fit in "$metal" C; do
        trajectory "fp64-$fit" "nep:$fit" nhc 0.6
    done
done
