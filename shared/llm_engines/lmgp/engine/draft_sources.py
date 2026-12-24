# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Drafts from repeated text and the choice of a verification window, for any model that verifies drafts, with ideas of Strata (MIT License, https://github.com/Niko1221/Strata).
"""When a text repeats (an edit of code, a quotation), what followed its earlier occurrence is a free draft: no weights, no GPU. A verification checks these drafts like those of a drafter, so
the output does not depend on them. The measured time of a verification by rows and the measured acceptance decide whether a window pays.
Where a text is copied word for word, the copy windows of the models that offer it (lm_engine_wide_rows) open past the drafter's widest, to WIDE_ROWS rows: TensorFold's
widecopy (Apache License 2.0, https://github.com/aktor-lab/TensorFold) showed copies verified 127 drafts at a time decoding about twice as fast as 31 at a time."""
import os

import torch


MATCH_BUCKETS = (6, 12, 24)  # match lengths: the longer, the likelier its continuation
PRIOR_RATE = (0.75, 0.88, 0.93, 0.96)  # the rate of a bucket before its measures, worth PRIOR_WEIGHT of them
PRIOR_WEIGHT = 4.0
FADE = 0.97  # older windows fade from the rates
COST_WEIGHT = 0.1  # of a new measure, in the time of a window
SHAPE_PER_ROW = 0.45  # the time of a row against the first, for the sizes not measured yet
TOKENS_WEIGHT = 0.05
CONFIDENCE_FADE = 0.995  # the acceptance of a drafter's confidences fades slowly
CONFIDENCE_BUCKETS = 8
PASS_START, PASS_WEIGHT, PASS_SPIKE = 8, 0.1, 1.5  # the time of a pass: the fastest of its first measures, then a new one weighs this, counted for at most this many times the time known (other work on the GPU)
WIDE_ROWS = (32, 64, 128) if "wide_copy" in os.environ.get("WGP_FN_ENABLE", "").split(",") else ()  # the rows of copy windows past the drafter's widest (few sizes: a graph each), until proven on the GPU
WIDE_MATCH = 24  # where wide windows are on, a repeated text this long is copied within the drafter's sight too: what followed it follows again 98 % of the time (recorded Deepy sessions)
WIDE_REACH = 4  # a wide window copies at most this many times the tokens that matched
WIDE_STREAK = 1  # copy windows in a row accepted in full, each as wide as the drafter's widest at least, before a wider one

class SuffixDrafter:
    """The tokens that followed the longest earlier occurrence of a text's last tokens. An index of the trigrams of the text gives their WAYS latest places; each is extended backwards up to max_match,
    the longest wins, the latest among equals. Bounded by the context of the sequence, about 200 bytes per token."""
    WAYS = 4

    def __init__(self, min_match=3, max_match=64):
        self.min_match, self.max_match = max(3, min_match), max_match
        self.history, self.index = [], {}
        self.distance = 0  # of the last proposal: how many tokens back its match ends

    def reset(self):
        self.history, self.index = [], {}

    def _append(self, tokens):
        history, index, ways = self.history, self.index, self.WAYS
        for token in tokens:
            history.append(token)
            end = len(history) - 1
            if end >= 2:
                key = (history[end - 2] << 40) | (history[end - 1] << 20) | token
                places = index.get(key)
                if places is None:
                    index[key] = [end]
                else:
                    places.insert(0, end)
                    del places[ways:]

    def sync(self, token_ids):
        """Follows the sequence's tokens: appends the new ones, starts again after a rewind."""
        known = len(self.history)
        if known > len(token_ids) or (known and self.history[-1] != token_ids[known - 1]):
            self.reset()
            known = 0
        if known < len(token_ids):
            self._append(token_ids[known:])

    def propose(self, count):
        """Up to count tokens and the length of their match, ([], 0) without a match of min_match tokens."""
        history = self.history
        current = len(history) - 1
        self.distance = 0
        if current < 3 or count <= 0:
            return [], 0
        places = self.index.get((history[current - 2] << 40) | (history[current - 1] << 20) | history[current], ())
        best, best_place, limit = 0, 0, self.max_match
        for place in places:
            if place < current:
                length = 0
                while length < limit and length <= place and history[place - length] == history[current - length]:
                    length += 1
                if length > best:
                    best, best_place = length, place
        if best < self.min_match:
            return [], 0
        self.distance = current - best_place
        tokens = history[best_place + 1:best_place + 1 + count]
        return (tokens * (count // len(tokens) + 1))[:count], best  # periodic text: the period goes on


class PointDrafts:
    """The distributions of drafts that are certain (copied from the text): each is its token with probability 1. A sampled verification accepts such a draft with the target's
    probability of it and, refused, draws among the target's other tokens: the sequence's law stays the target's, as with any drafts."""
    def __init__(self, tokens, vocab):
        self.tokens, self.vocab = tokens, vocab  # int64 [drafts], on the verification's device

    def __len__(self):
        return self.tokens.numel()

    def __getitem__(self, index):
        if isinstance(index, slice):
            return PointDrafts(self.tokens[index], self.vocab)
        return torch.zeros(self.vocab, dtype=torch.float32, device=self.tokens.device).scatter_(0, self.tokens[index].reshape(1), 1.0)

    def fill(self, q):
        """Their dense rows into q [drafts, vocabulary]."""
        q.zero_().scatter_(1, self.tokens.reshape(-1, 1), 1.0)


class WindowCosts:
    """What a verification window of each size costs on this machine and what the drafts bring, measured as they run: the expected tokens per millisecond of a window of lookup drafts against the
    drafter's windows."""
    def __init__(self, max_rows, margin=0.1, wide_rows=()):
        self.max_rows, self.margin = max_rows, margin
        self.wide_rows = tuple(wide_rows)  # the rows of copy windows past max_rows the model offers (WIDE_ROWS)
        self.wide = {}  # rows of a wide window -> [windows, milliseconds]: the fastest of the first PASS_START (the first one records its graph), then a mean
        self.full = 0  # copy windows in a row whose drafts were all accepted, each of max_rows rows at least
        self.cost = [0.0] * (max_rows + 1)  # milliseconds, by rows
        self.seen = [0] * (max_rows + 1)
        self.good, self.bad = [0.0] * 4, [0.0] * 4  # lookup drafts held and windows cut, by match bucket
        self.drafter_tokens, self.drafter_rows = 1.5, 2.0  # of a drafter's window
        self.draft_ms = 0.0  # a step of the drafter's chain
        self.held, self.offered = [0.0] * CONFIDENCE_BUCKETS, [0.0] * CONFIDENCE_BUCKETS  # by the drafter's confidence
        self.expected = self.chance = 1.0  # tokens and chance of the chain being built
        self.passes = {}  # drafts of a drafter's window -> [passes, milliseconds of a whole pass: its draft chain and its verification]
        self.ranges = {}  # the same, by range of experts in VRAM (chain_verdicts.with_residency): what the long chain's verdict of a range compares
        self.verdict_recorded = set()  # the verdict keys (a range of experts in VRAM each) this runner recorded in chain_verdicts

    def cost_of(self, rows):
        if self.seen[rows]:
            return self.cost[rows]
        total = weight = 0.0
        for other in range(1, self.max_rows + 1):
            if self.seen[other]:
                share = min(self.seen[other], 20)
                total += share * self.cost[other] * (1 + SHAPE_PER_ROW * (rows - 1)) / (1 + SHAPE_PER_ROW * (other - 1))
                weight += share
        return total / weight if weight else 1 + SHAPE_PER_ROW * (rows - 1)

    @staticmethod
    def _bucket(match):
        return sum(match >= limit for limit in MATCH_BUCKETS)

    def rate(self, match):
        bucket = self._bucket(match)
        return (self.good[bucket] + PRIOR_WEIGHT * PRIOR_RATE[bucket]) / (self.good[bucket] + self.bad[bucket] + PRIOR_WEIGHT)

    def lookup_rows(self, available, match, wide=0):
        """The rows of the window of lookup drafts that pays best, 0 if the drafter's window pays more. available: the copied drafts a window up to max_rows may take;
        wide: those a wide window may take now (the copy, its KV page, the token budget), 0 for none."""
        rate, expected, chance, best, best_rows = self.rate(match), 1.0, 1.0, 0.0, 0
        for drafts in range(1, min(available, self.max_rows - 1) + 1):
            chance *= rate
            expected += chance
            value = expected / self.cost_of(drafts + 1)
            if value > best:
                best, best_rows = value, drafts + 1
        drafter = self.drafter_tokens / self.cost_of(min(self.max_rows, max(1, round(self.drafter_rows))))
        if best <= drafter * (1 + self.margin):
            return 0
        if best_rows == self.max_rows and self.full >= WIDE_STREAK and wide:  # the copy took all its drafts and they held: wider windows
            return self._widen(rate, best, wide, match)
        return best_rows

    def _widen(self, rate, value, available, match):
        """The rows of the copy window that pays best from max_rows (value: its tokens per millisecond) and the wide windows the copy's tokens and match allow, as they run: a size
        not measured yet is tried once the narrower ones were (a size whose first window recorded its graph counts as not measured)."""
        best_rows = self.max_rows
        for rows in self.wide_rows:
            drafts = rows - 1
            if drafts > available or drafts > WIDE_REACH * match:
                break
            entry = self.wide.get(rows)
            if entry is None or entry[0] < 2:
                return rows
            expected = (1 - rate ** (drafts + 1)) / (1 - rate)
            if expected / entry[1] > value:
                best_rows, value = rows, expected / entry[1]
        return best_rows

    def _spent(self, rows):
        return self.cost_of(rows) + self.draft_ms * max(0, rows - 2)  # the first draft comes with the catch-up of the verified rows

    def start_chain(self):
        self.expected = self.chance = 1.0

    def keep_draft(self, rows, confidence):
        """Whether a draft of this confidence pays for the row it adds to a window of these rows: the tokens per millisecond of the window must grow, at the measured costs and the measured acceptance of this
        confidence (until measured, as likely as the drafter says)."""
        bucket = min(CONFIDENCE_BUCKETS - 1, int(confidence * CONFIDENCE_BUCKETS))
        chance = self.chance * (self.held[bucket] + PRIOR_WEIGHT * confidence) / (self.offered[bucket] + PRIOR_WEIGHT)
        if (self.expected + chance) / self._spent(rows + 1) <= self.expected / self._spent(rows):
            return False
        self.expected += chance
        self.chance = chance
        return True

    def observe_confidences(self, confidences, accepted):
        """Draft j was reached when the drafts before it held, it held when j < accepted."""
        for index, confidence in enumerate(confidences[:accepted + 1]):
            bucket = min(CONFIDENCE_BUCKETS - 1, int(confidence * CONFIDENCE_BUCKETS))
            self.held[bucket] = CONFIDENCE_FADE * self.held[bucket] + (index < accepted)
            self.offered[bucket] = CONFIDENCE_FADE * self.offered[bucket] + 1.0

    def observe_pass(self, drafts, milliseconds, verdict_key=None):
        for passes in (self.passes,) if not verdict_key else (self.passes, self.ranges.setdefault(verdict_key, {})):
            entry = passes.setdefault(drafts, [0, milliseconds])
            entry[0] += 1
            entry[1] = min(entry[1], milliseconds) if entry[0] <= PASS_START else entry[1] + PASS_WEIGHT * (min(milliseconds, PASS_SPIKE * entry[1]) - entry[1])

    def pass_ratio(self, usual, long, samples, verdict_key=None):
        """The time of a pass with `long` drafts against one with `usual`, None until both were measured `samples` times; with verdict_key,
        in that range of experts in VRAM only: a long pass timed with experts streamed is never compared with a usual one timed with all in VRAM."""
        passes = self.passes if verdict_key is None else self.ranges.get(verdict_key, {})
        short, longer = passes.get(usual), passes.get(long)
        return None if short is None or longer is None or min(short[0], longer[0]) < samples else longer[1] / short[1]

    def observe_draft(self, milliseconds):
        self.draft_ms += COST_WEIGHT * (milliseconds - self.draft_ms) if self.draft_ms else milliseconds

    def observe(self, rows, milliseconds, accepted, lookup, match=0):
        if rows > self.max_rows:  # a wide copy window
            entry = self.wide.setdefault(rows, [0, milliseconds])
            entry[0] += 1
            entry[1] = min(entry[1], milliseconds) if entry[0] <= PASS_START else entry[1] + PASS_WEIGHT * (min(milliseconds, PASS_SPIKE * entry[1]) - entry[1])
        else:
            self.cost[rows] = (1 - COST_WEIGHT) * self.cost[rows] + COST_WEIGHT * milliseconds if self.seen[rows] else milliseconds
            self.seen[rows] += 1
        self.full = self.full + 1 if lookup and accepted == rows - 1 and rows >= self.max_rows else 0
        if lookup:
            bucket = self._bucket(match)
            self.good[bucket] = FADE * self.good[bucket] + accepted
            self.bad[bucket] = FADE * self.bad[bucket] + (accepted < rows - 1)
        else:
            self.drafter_tokens += TOKENS_WEIGHT * (accepted + 1 - self.drafter_tokens)
            self.drafter_rows += TOKENS_WEIGHT * (rows - self.drafter_rows)


MEASURED_FADE, MEASURED_PRIOR, MEASURED_WEIGHT, MEASURED_SAMPLES = 0.9, 0.6, 2.0, 3
MEASURED_IDLE = 0.97  # what is known of the acceptance, kept at this share per plain pass (no draft verified)
MEASURED_STEP = 0.15  # a draft more, against the largest count measured, while a single count with drafts is measured
MEASURED_PASS_WEIGHT, MEASURED_PASS_SPIKE = 0.1, 1.5  # a new pass in the mean time of its count; counted for at most this many times that mean (a capture, another program)
MEASURED_STALE = 32  # windows after which the time of a count next to the choice is measured again


class MeasuredDrafts:
    """The drafts of a window chosen from what this machine measures (an automatic count): the passes' mean times by number of drafts (0 drafts: a plain pass) and the recent
    acceptance of each draft position (draft k is verified when the drafts before it held). The count that gives the most tokens per millisecond is taken, 0 when no window pays for
    itself: drafts never decode slower than no drafts, whatever the context length, the cache layout, the weights' placement or the text. While no draft is verified (plain passes) what
    is known of the acceptance fades: the estimates return to their priors (the first position: MEASURED_PRIOR, the next ones: the rate of the position before) and drafts are tried
    again, so the choice never stays at 0 from a few unlucky windows. The count above the choice is measured once it can be chosen (one window in 4 until it has MEASURED_SAMPLES passes),
    and a count next to the choice that runs were measured with but no window in the last MEASURED_STALE is measured again (the count above in one window of MEASURED_STALE, the one
    below in another): a time raised by another program's work does not keep a count out, and a count never run (its graphs not captured yet) is only reached through the choice."""
    def __init__(self, costs, limit):
        self.costs, self.limit = costs, limit
        self.held, self.reached = [0.0] * limit, [0.0] * limit
        self.ms, self.samples = [0.0] * (limit + 1), [0] * (limit + 1)  # the mean time of a pass by its drafts (the first of each count left out: its graph is captured there)
        self.measured = [0] * (limit + 1)  # the window that last measured each count
        self.windows = 0

    def observe_pass(self, drafts, milliseconds):
        """Means, not the fastest passes: where experts run on the CPU the time of a pass varies with the experts its rows route to, and more rows reach more of them."""
        self.samples[drafts] += 1
        count = self.samples[drafts] - 1
        if count == 1:
            self.ms[drafts] = milliseconds
        elif count > 1:
            self.ms[drafts] += max(MEASURED_PASS_WEIGHT, 1.0 / count) * (min(milliseconds, MEASURED_PASS_SPIKE * self.ms[drafts]) - self.ms[drafts])
        self.measured[drafts] = self.windows
        if drafts == 0:
            for index in range(self.limit):
                self.held[index] *= MEASURED_IDLE
                self.reached[index] *= MEASURED_IDLE

    def observe(self, drafts, accepted):
        for index in range(min(drafts, accepted + 1)):
            self.held[index] = MEASURED_FADE * self.held[index] + (index < accepted)
            self.reached[index] = MEASURED_FADE * self.reached[index] + 1.0

    def pass_times(self, limit):
        """Milliseconds of a pass by drafts, 0 to limit: measured (a count's second pass on), else a line between the measured counts around it; above the largest, the step of the two
        largest measured counts with drafts (one alone: MEASURED_STEP of its time), never below 0 (one slow pass of the smaller count gave negative times); below the smallest, SHAPE_PER_ROW per draft. Nothing measured yet: relative units."""
        known = [count for count in range(self.limit + 1) if self.samples[count] > 1]
        if not known:
            return [1 + SHAPE_PER_ROW * drafts for drafts in range(limit + 1)]
        drafted, times = [count for count in known if count], []
        for drafts in range(limit + 1):
            below, above = max((count for count in known if count <= drafts), default=None), min((count for count in known if count >= drafts), default=None)
            if below == drafts:
                times.append(self.ms[drafts])
            elif below is not None and above is not None:
                times.append(self.ms[below] + (self.ms[above] - self.ms[below]) * (drafts - below) / (above - below))
            elif below is None:
                times.append(self.ms[above] * (1 + SHAPE_PER_ROW * drafts) / (1 + SHAPE_PER_ROW * above))
            else:
                step = max(0.0, self.ms[drafted[-1]] - self.ms[drafted[-2]]) / (drafted[-1] - drafted[-2]) if len(drafted) > 1 else MEASURED_STEP * self.ms[below]
                times.append(self.ms[0] * (1 + SHAPE_PER_ROW) + step * (drafts - 1) if below == 0 else self.ms[below] + step * (drafts - below))
        return times

    def best(self, limit):
        times = self.pass_times(limit)
        rate, expected, chance, best, best_value = MEASURED_PRIOR, 1.0, 1.0, 0, 1.0 / times[0]
        for drafts in range(1, limit + 1):
            rate = (self.held[drafts - 1] + MEASURED_WEIGHT * rate) / (self.reached[drafts - 1] + MEASURED_WEIGHT)  # little known of a position lately: as the one before it
            chance *= rate
            expected += chance
            value = expected / times[drafts]
            if value > best_value:
                best, best_value = drafts, value
        return best

    def choose(self, limit):
        limit = min(limit, self.limit)
        self.windows += 1
        best = self.best(limit)
        if best < limit and self.samples[best + 1] <= MEASURED_SAMPLES and self.windows % 4 == 0:
            return best + 1  # the count above the choice is not measured yet
        phase = self.windows % MEASURED_STALE
        if phase == 0 and best < limit and self.samples[best + 1] and self.windows - self.measured[best + 1] >= MEASURED_STALE:
            return best + 1
        if phase == MEASURED_STALE // 2 and best > 0 and self.windows - self.measured[best - 1] >= MEASURED_STALE:
            return best - 1
        return best


CONFIDENT_EDGES = (0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.97, 0.99)  # bins of a draft's probability under its drafter (the drafted token's)
CONFIDENT_PRIOR = {False: ((0.135, 0.263, 0.424, 0.506, 0.686, 0.752, 0.87, 0.872, 0.981), (0.039, 0.193, 0.299, 0.401, 0.557, 0.659, 0.715, 0.842, 0.959)),
                   True: ((0.311, 0.38, 0.367, 0.417, 0.58, 0.509, 0.576, 0.73, 0.94), (0.223, 0.3, 0.31, 0.383, 0.328, 0.391, 0.52, 0.596, 0.93))}  # rate of a draft reached, by bin: the first draft, the next ones; greedy, sampled (Inkling 2's DSpark head on prose, tool JSON and code, 6K and 28K contexts)
CONFIDENT_WEIGHT, CONFIDENT_FADE = 4.0, 0.98  # the prior counts for this many windows of its bin; a bin's measures fade at each new one
CONFIDENT_CAPTURE_MS = 250.0  # the first pass of a count: its graphs are captured there (218 to 344 ms at a 28K context on an RTX 5090, against 17 to 24 after)
CONFIDENT_UNIT_MS = 15.0  # a plain pass, while no pass is measured yet (pass_times in relative units)
CONFIDENT_SHORT, CONFIDENT_RECENT = 3, 8  # the short chain, while none of the last CONFIDENT_RECENT windows took all its drafts


class ConfidentDrafts:
    """The drafts of each window chosen from the drafter's own probabilities of the drafts of that window: each draft's probability, calibrated on the running text (the rate
    at which drafts of that probability bin held, for the first draft and the next ones, from a prior fitted offline), gives the expected tokens of each count, and the count that
    gives the most tokens per millisecond at the pass times measured by `measured` (a MeasuredDrafts, also kept as the history-only rule) is taken. A count never run (its graphs
    not captured) is taken only once the tokens it would have gained since add up to what its capture costs; until then the best of the counts already run."""
    def __init__(self, measured):
        self.measured = measured
        bins = len(CONFIDENT_EDGES) + 1
        self.held = {sampled: [[0.0] * bins, [0.0] * bins] for sampled in (False, True)}
        self.reached = {sampled: [[0.0] * bins, [0.0] * bins] for sampled in (False, True)}
        self.credit = [0.0] * (measured.limit + 1)
        self.recent = []  # the counts of the latest CONFIDENT_RECENT windows
        self.retried, self.wait = 0, MEASURED_STALE  # _measured_again: the window of its last count, the windows before the next one

    def span(self, limit, sampled):
        """The drafts of the chain to compute for the next window: its count is chosen among them. A sampled draft costs about 0.45 ms of the
        chain: CONFIDENT_SHORT while the recent windows took fewer, the whole chain once one took them all; a greedy draft costs little, the
        whole chain always (shortened, greedy code and prose lost 3 to 9 % at 56K). Two lengths only: a chain of another length is another
        graph, captured at its first use (a chain following the recent choices paid 30-60 ms captures)."""
        return limit if not sampled or max(self.recent, default=limit) >= CONFIDENT_SHORT else min(limit, CONFIDENT_SHORT)

    @staticmethod
    def _bin(probability):
        return sum(probability >= edge for edge in CONFIDENT_EDGES)

    def rates(self, confidences, sampled):
        rates = []
        for index, probability in enumerate(confidences):
            group, cell = min(index, 1), self._bin(probability)
            held, reached = self.held[sampled][group][cell], self.reached[sampled][group][cell]
            rates.append((held + CONFIDENT_WEIGHT * CONFIDENT_PRIOR[sampled][group][cell]) / (reached + CONFIDENT_WEIGHT))
        return rates

    def choose(self, confidences, limit, sampled):
        """The drafts to verify among the first `limit` of a chain whose drafts have these probabilities."""
        measured = self.measured
        limit = min(limit, len(confidences), measured.limit)
        measured.windows += 1
        times, expected, chance = measured.pass_times(limit), [1.0], 1.0
        for rate in self.rates(confidences[:limit], sampled):
            chance *= rate
            expected.append(expected[-1] + chance)
        values = [expected[drafts] / times[drafts] for drafts in range(limit + 1)]
        best = max((drafts for drafts in range(limit + 1) if drafts == 0 or measured.samples[drafts]), key=lambda drafts: values[drafts])
        unit = 1.0 if any(count > 1 for count in measured.samples) else CONFIDENT_UNIT_MS  # milliseconds of a unit of `times`
        unlocked = None
        for drafts in range(limit + 1):  # the counts never run that would do better: what each would bring, against its capture
            if values[drafts] > values[best] and not measured.samples[drafts]:
                self.credit[drafts] += (values[drafts] - values[best]) * times[best]
                if self.credit[drafts] >= CONFIDENT_CAPTURE_MS / unit * values[best] and (unlocked is None or values[drafts] > values[unlocked]):  # the tokens a capture costs
                    unlocked = drafts
        best = self._measured_again(best, expected, times) if unlocked is None else unlocked
        self.recent = [*self.recent[1 - CONFIDENT_RECENT:], best]
        return best

    def _measured_again(self, best, expected, times):
        """A count its measured time keeps out, not run for MEASURED_STALE windows, is measured afresh where the time expected from the plain pass would make it the choice.
        Without it one slow pass (a stage's capture in the first pass timed, another program's work) kept the drafts off until the model was reloaded. Each count measured
        again doubles the wait for the next one until drafts are the choice: where they are slow (experts on the CPU) the trials cost next to nothing."""
        measured = self.measured
        if best > 0:
            self.wait = MEASURED_STALE
        if measured.samples[0] < 2 or measured.windows - self.retried < self.wait:
            return best
        hoped = [expected[drafts] / (times[0] * (1 + SHAPE_PER_ROW + MEASURED_STEP * (drafts - 1))) if drafts != best and measured.samples[drafts] > 1
                 and measured.windows - measured.measured[drafts] >= MEASURED_STALE else 0.0 for drafts in range(len(times))]
        drafts = max(range(len(times)), key=hoped.__getitem__)
        if drafts == 0 or hoped[drafts] <= expected[best] / times[best]:
            return best
        self.retried, self.wait, measured.samples[drafts] = measured.windows, 2 * self.wait, 1  # (its next pass sets its time)
        return drafts

    def observe(self, confidences, drafts, accepted, sampled):
        """Draft k was reached when the drafts before it held, it held when k < accepted."""
        for index in range(min(drafts, accepted + 1)):
            group, cell = min(index, 1), self._bin(confidences[index])
            self.held[sampled][group][cell] = CONFIDENT_FADE * self.held[sampled][group][cell] + (index < accepted)
            self.reached[sampled][group][cell] = CONFIDENT_FADE * self.reached[sampled][group][cell] + 1.0


class CompactDrafts:
    """The draft distributions of a window: entries of the chain's proposals, dense rows only when asked (the reference sampler)."""
    def __init__(self, chain, count):
        self.chain, self.count = chain, count

    def __len__(self):
        return self.count

    def _dense(self, row):
        chain = self.chain
        count = int(chain.counts[row])
        q = torch.zeros(chain.target_vocab, dtype=torch.float32, device=chain.q.device)
        q[torch.from_numpy(chain.ids[row, :count].copy()).long().to(q.device)] = torch.from_numpy(chain.probs[row, :count].copy()).to(q.device)
        return q

    def __getitem__(self, index):
        return [self._dense(row) for row in range(*index.indices(self.count))] if isinstance(index, slice) else self._dense(index)

    def load(self):
        self.chain.load(self.count)


class DeviceDrafts(CompactDrafts):
    """The draft distributions of a GPU chain: its proposals stay in device memory (read back only for the reference sampler)."""
    def _dense(self, row):
        chain = self.chain
        count = int(chain.device_counts[row])
        q = torch.zeros(chain.target_vocab, dtype=torch.float32, device=chain.q.device)
        q[chain.device_ids[row, :count].long()] = chain.device_probs[row, :count]
        return q

    def load(self):
        self.chain.load_device(self.count)
