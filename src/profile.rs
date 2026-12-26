use std::time::Duration;

/// Cumulative elapsed times for diagnostic builds. Use `profile-workers` to
/// time whole assignments or `profile` for additional NEP site timings.
/// Worker times can exceed wall time. Timers themselves perturb performance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Profile {
    /// Neighbor construction, packing and scheduling.
    pub rebuild: Duration,
    /// Grid creation, image enumeration and bin assignment, part of rebuild.
    pub binning: Duration,
    /// Recovering local coordinates of distant owners, included in binning.
    pub rebasing: Duration,
    /// Reordering coordinates by bin, part of rebuild.
    pub packing: Duration,
    /// Neighbor search including dispatch and join, part of rebuild.
    pub search: Duration,
    /// Merging list fragments, part of rebuild.
    pub assembly: Duration,
    /// Compaction and assigning rows to workers, part of rebuild.
    pub balance: Duration,
    /// Parallel kernel layout preparation, part of rebuild.
    pub layout: Duration,
    /// Position and ghost refresh without rebuilding.
    pub refresh: Duration,
    /// Team dispatch through last worker completion.
    pub compute: Duration,
    /// Merging private force, energy and virial buffers.
    pub reduce: Duration,
    /// Sum over force calls and workers.
    pub worker_sum: Duration,
    /// Sum of the mean interval for each call over active workers.
    pub worker_mean: Duration,
    /// Sum over force calls of the longest worker interval in each call.
    pub worker_longest: Duration,
    /// NEP descriptor construction, summed across workers.
    pub forward: Duration,
    /// Angular moment contraction, included in forward. Portable NEP
    /// also computes the angular expansion during this interval.
    pub moments: Duration,
    /// Angular invariants and their adjoints, summed across workers.
    pub invariants: Duration,
    /// Dense network and its input gradient, summed across workers.
    pub network: Duration,
    /// NEP edge derivatives and scatter, summed across workers.
    pub backward: Duration,
}

/// Diagnostic counters from a single force evaluation on one worker.
/// Packets start with neighbors of the same species. Portable NEP
/// groups active radial and angular edges separately. AVX-512 groups
/// buffered edges, skips inactive angular packets and can combine two
/// partial packets after their species-specific angular projections.
/// All durations are elapsed time, including possible descheduling.
/// Packet counters and NEP component timings are zero with only
/// `profile-workers`, which leaves the inner site loop uninstrumented.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerProfile {
    /// Time from the start of dispatch until this worker started computing.
    pub delay: Duration,
    /// Time between starting and finishing this worker's force assignment.
    pub elapsed: Duration,
    /// First center in the assignment.
    pub first: usize,
    /// Number of centers.
    pub centers: usize,
    /// Number of buffered edges.
    pub edges: usize,
    /// Maximum logical packet width, or zero for pair laws.
    pub packet_width: usize,
    /// NEP centers projected by the Portable one- or two-bond path.
    pub direct_centers: usize,
    /// NEP centers packed across AVX-512 lanes for both directions.
    pub grouped_centers: usize,
    /// Logical NEP packets evaluated for the radial expansion, including tails.
    pub packets: usize,
    /// Packets outside every cutoff skipped after checking the current
    /// geometry. AVX-512 NEP only. Excluded from `packets`.
    pub skipped_packets: usize,
    /// Number of edges within their radial cutoff in these packets.
    pub radial_lanes: usize,
    /// Lanes launched by radial projection, including masked lanes.
    pub radial_slots: usize,
    /// Logical angular packets used for descriptors and differentiation.
    pub angular_packets: usize,
    /// Angular packets saved by joining two partial packets on AVX-512.
    pub joined_packets: usize,
    /// Number of active angular lanes.
    pub angular_lanes: usize,
    /// Lanes used by the angular computations, including masked lanes.
    pub angular_slots: usize,
    /// Number of NEP network batches.
    pub batches: usize,
    /// NEP descriptor construction.
    pub forward: Duration,
    /// Angular moment contraction, included in forward. Portable NEP
    /// also computes the angular expansion during this interval.
    pub moments: Duration,
    /// Angular invariants and adjoints.
    pub invariants: Duration,
    /// Dense network and input gradient.
    pub network: Duration,
    /// Edge derivatives and scatter.
    pub backward: Duration,
}
