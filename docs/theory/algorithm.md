# Algorithm

This page describes how `jetsum` turns a bank of masks into a sequence of sums: the representation of masks, the tree of
shared partial sums, the choice of steps, and the thinning of a bank. The first two follow
[Gupta et al. (2024)](https://arxiv.org/abs/2412.10678). The choice of steps is specific to this implementation.

## Problem

Given data $x[s, b]$ with $N_s$ slices along the summation axis, and masks $w_m[s, \tau]$, the output is

$$
Y[m, b] = \sum_{s=0}^{N_s-1} \sum_\tau x[s, b + \tau]\, w_m[s, \tau].
$$

For dedispersion, $s$ is the frequency channel and $b$ is time. For a drift search, $s$ is time and $b$ is the frequency
channel. If the data have unit noise variance, $Y$ divided by $\sqrt{\sum w_m^2}$ is the S/N of the mask.

## Traces

Most of a mask is zero. In each slice only a short run of samples has weight, so a mask is stored as one 1-D kernel per slice
and the position at which the kernel starts. The paper calls this a *trace*. `MaskBank` holds the start of every kernel in an
array of shape `(n_mask, n_slice)` and a second array that identifies the kernel. Zeros at either end of a kernel are removed
and equal kernels are stored once, so two slices have equal kernels exactly when their kernel numbers are equal.

## Tree of partial sums

Two masks can share work when they agree over a range of slices, up to a shift. The tree finds all such agreements for
ranges whose length is a power of two.

- At level 0, a *product* is one slice of the data convolved with one kernel. Two masks that use the same kernel in the same slice
  share this product, whatever its position.
- At level $l + 1$, a product is the sum of two products of level $l$ from neighbouring ranges, the second shifted by some offset.
  It is identified by three numbers: the two products and the offset.

A table of the triples seen so far ensures that each product exists once. The top level has one product per distinct mask.
Each product above level 0 costs one addition per output sample. `EsamTree.summary()` prints the number of products at each
level.

The number of products in the middle of the tree decides the cost. At the bottom there are few, because short ranges of a track look
alike. At the top there are as many as there are masks.

```mermaid
flowchart BT
    subgraph l0 ["level 0: one slice"]
        a0["slice 0"]
        a1["slice 1"]
        a2["slice 2"]
        a3["slice 3"]
    end
    subgraph l1 ["level 1: two slices"]
        b0["slices 0-1"]
        b1["slices 0-1, other offset"]
        b2["slices 2-3"]
    end
    subgraph l2 ["level 2: masks"]
        m0["mask 0"]
        m1["mask 1"]
    end
    a0 --> b0
    a1 --> b0
    a0 --> b1
    a1 --> b1
    a2 --> b2
    a3 --> b2
    b0 --> m0
    b2 --> m0
    b1 --> m1
    b2 -->|"shifted"| m1
```

## Choice of steps

The published algorithm evaluates every level in turn. This minimizes additions, but each addition then reads two samples from memory
and writes one. On a GPU the memory transfers take much longer than the addition.

Any level can also be computed from any lower one. A product of level $j$ is a sum of up to $2^{j-i}$ products of level $i$, whose
offsets follow from the tables in between. Skipping levels repeats some additions and saves a write and a read of every product that
is skipped. A plan is a list of levels to visit. The extremes are familiar:

- input → output is brute force: each mask is summed directly from the data;
- input → 0 → 1 → … → output is the published algorithm.

The time of a step depends on its source, its destination and the kernel variant, but hardly on the other steps. The best plan is
therefore a shortest path between the input and the output, where each step is an edge whose length is its time. The planner takes
the lengths from a cost model (`estimate`) or from timings on the GPU (`measure`, `patient`), and finds the path by dynamic
programming. The [benchmarks](../usage/benchmarks.ipynb) compare planned steps with both extremes.

FFTW plans in a similar way: it composes a transform from steps, times the candidates and remembers the result as wisdom.

## Tracks from shared pieces

The tree can only share partial sums that masks have in common. Straight tracks of 16 integrations have few, because
each track moves from one channel to the next at its own times. With `tracks='shared'`, which is the default for
`plan='hybrid'`, a narrowband search instead builds its fast tracks from a small set of pieces.

A piece is a mask of four integrations. The drift rates are divided into blocks, and the pieces of a block have one of four slopes,
spread evenly over it. Each trial uses the slope nearest to its own, and shifts its pieces by whole channels to follow
its track. A block of 16 integrations then needs only 16 different sums of four integrations, however many trials it has. The width of a block,
$\Delta$ channels per integration, is a power of two between a quarter and a half of the drift rate. A piece departs from its track by up to
$\Delta/4$ channels, which is small beside the smearing. This no longer holds for slow tones, so trials below
2 channels per integration keep the masks that were fitted to them, as do curved tracks.

The spacing of the `'hybrid'` trials follows the blocks: every whole-channel shift up to 4 channels per integration, then
$\Delta$ channels. The table compares the plans for 16 integrations of 18.25 s, channels of 2.79 Hz and drift rates within ±4 Hz/s. The S/N is
that of simulated tones without noise at random drift rates and starting positions, relative to `'optimal'`. The times are for
2^18 + 384 channels on an NVIDIA RTX A4500, with one boxcar width.

| `plan` | `tracks` | Trials | Sums of four integrations | Mean S/N | Lowest S/N | Time |
|---|---|---|---|---|---|---|
| `'optimal'` | `'separate'` | 783 | 1970 | 1 | 1 | 10.3 ms |
| `'stepped'` | `'separate'` | 149 | 524 | 0.970 | 0.83 | 3.6 ms |
| `'hybrid'` | `'separate'` | 279 | 910 | 0.992 | 0.92 | 5.5 ms |
| `'hybrid'` | `'shared'` | 279 | 340 | 0.980 | 0.91 | 2.5 ms |

## Thinning of a bank

The paper's ESAM($t$, $s$) chooses the masks as well as the sums. It lays out candidates on a fine grid with step $s$ and goes through
them in order. A candidate's mask is added only if no mask that is already in the bank recovers a fraction $t$ of the S/N that the
candidate's own mask would give. Every candidate signal is then recovered with at least that fraction, with masks concentrated where
S/N changes quickly.

`greedy_prune` does this for candidates with any number of parameters. It compares each candidate only with the nearest masks in parameter
space, instead of all of them. This can add a few masks but cannot violate the guarantee. For DM trials, which are ordered in
one parameter, `greedy_prune_ordered` is faster.

The guarantee holds for the candidate signals, which begin at the centre of a sample, and is relative to the binary mask of
each. A signal that begins near the edge of a sample loses some more, because its power is divided between two samples. The figures
in [dispersed pulse searches](../usage/frb.ipynb) include this loss.

## Signals that sweep

Drifting tones and dispersed pulses are the same signal seen along different axes. Within one slice, the signal moves at a nearly
uniform rate from one position on the shift axis to another, and spreads its power evenly in between. `Sweeps` stores these intervals.
Masks, simulated data and S/N estimates for both kinds of search are derived from it.

With `quantise='all'`, a mask includes every sample that the signal touches, as in the paper. With `'snr'`, samples at the ends of the
interval are left out if they contain less signal than their noise is worth, which raises the S/N of the mask.

Both choices assume a signal that starts at a known position within a sample. With `'mean'`, the mask has the highest S/N averaged over
starting positions. For any one mask, the average S/N over a range of positions equals the S/N of the average signal, so the best mask
simply holds the samples in which the average signal is strongest. A sweep of exactly two samples shows the difference. If it starts at the centre
of a sample it touches three, and `'snr'` keeps all three. On average over starting positions, a mask of two samples gives 7 % more S/N.

Drifting tones use `'mean'` where they cross at least one channel per integration, and `'snr'` where they drift more slowly. In a slow drift the
average mask is wider, but the extra width is not needed: tracks at neighbouring drift rates move to the next channel at different times, and one of
them usually suits the starting position.
