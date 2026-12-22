# Changelog

All notable changes to `phylokit-mcp` are recorded here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`simulate_alignment(newick_path=...)` reads the tree from a file**, as
  every other tool that takes FASTA or Newick already took a path. `--root`
  confines it like `fasta_path` and `trees_path`.

- **`select_substitution_model` replies carry `reproducibility`.** ModelFinder
  reads the wall clock, so the same alignment and seed can return different
  trailing digits and, between close models, a different `best_model` (TPM2
  and TPM2u, measured). The `seed` argument said it fixed the search; the
  reply now says it does not, as `infer_tree`'s does.

### Fixed

- **An oversized input is refused without first being built.** Four calls paid
  for the whole input before a limit was checked, or for the square of it:
  `compare_trees` on deeply nested redundant brackets took time quadratic in
  the depth (100 KB held the server for 104 s) and is now linear; a
  `trees_path` file of many trees, a `simulate_alignment` tree over 200 tips
  and a FASTA of more than 200 sequences took many times their size in memory.
  The refusals say the same as before, with exact counts.

- **Ctrl-C during an engine call made from Python no longer breaks the
  process.** Called on the main thread, `infer_tree`,
  `select_substitution_model` and `simulate_alignment` could take the
  `KeyboardInterrupt` inside piqtree's own cleanup. The process was left in
  a deleted directory (every later engine call then failed), with stdout and
  stderr on `/dev/null`, or with a `piqtree_*` directory in `TMPDIR`. Signal
  handlers written in Python now run when the engine call has ended. The
  MCP server was not affected: its engine calls run on worker threads.

- **Without piqtree, each engine tool says how to install it.** The hint was
  raised as a `RuntimeError`, which an MCP caller sees only as "Error
  executing tool", and `infer_tree` and `simulate_alignment` failed on an
  import before reaching it. It is now a refusal, and still a
  `RuntimeError`.

- **`simulate_alignment(seed=2**31-1)` is a fixed seed.** Given that one value,
  IQ-TREE's simulator draws a new seed on every call, so each call returned
  different sequences while reporting the same seed. It is now simulated under
  another fixed seed. Every other seed simulates what it did.

- **A model with no rate categories (`JC+G0`, `JC+R0`) is refused by name**
  before the engine runs, instead of failing as a crash.

- **`set_roots` refuses one path given as a bare string.** It was read as a
  list of its characters, so `set_roots("/srv")` made `/` a root and every
  path on the host readable. `--root` and `PHYLOKIT_ROOTS` were not affected.

- **A number is no longer compared at one precision and printed at another.**
  A model exactly 2.0 behind the best (2.0000000000002 in floating point) is
  now listed in `indistinguishable_from_best`; ties are judged on the `delta`
  the reply prints. `poorly_resolved` prints 16 of 23 clades as 69.6%, not as
  the 70% it says was missed. And 49.996% gaps no longer fires the 50%
  `gappy_alignment` advisory: `fraction_gaps` keeps the decimals (0.49996)
  that hold a share under 0.5 below it, and four places otherwise.

- **With roots set, a refusal for a path outside them no longer says where
  the path leads.** It printed the path's `os.path.realpath`, so a confined
  caller could learn the target of any symlink on the host, and the refusal
  for an outside symlink differed from the one for a name that does not
  exist, though SECURITY.md promises they are the same. The refusal now
  names only the path as given and the roots.

- **With roots set, an `out_path` naming a root directory itself is refused
  as outside the roots, not as a race.** The name check judged the path,
  which is inside, while the file would be created in the root's parent,
  which is not; the descriptor check then refused it with "the path changed
  between the check and the open" though nothing had changed. The name
  check now also judges the directory the file is created in.

- **Over MCP, an argument reaches the tool as the client sent it.**
  pydantic's lax mode read JSON `true` as the integer 1, so
  `simulate_alignment(length=true)` simulated one site, `seed=true` ran
  seed 1 and `map_positions(position=true)` answered for residue 1, though
  each schema says `integer` and the same call made directly is refused. The
  bool now reaches the tool's own check, which refuses it by name
  (`got True`). And the SDK JSON-decoded a string given for a `str | None`
  argument, so `"null"` was read as absent: a row named `null` could not be
  addressed, and `fasta_path="null"` was refused as if no input were given.
  The published input schemas are unchanged.

- **Every queued call sends progress, not only the first 40.** A sync tool
  ran its heartbeat on anyio's shared worker pool, which lends 40 threads at
  once, so with the engine busy the 41st and later calls of a turn waited
  for a thread silently, and a client with an idle timeout could abort them.
  A call waiting for a thread now sends progress from the event loop, and
  hands over to its thread's heartbeat when it starts, with values that keep
  rising. The pool's cap of 40 threads is kept, so a burst of calls does not
  cost a thread each.

- **`newick_with_support` no longer rounds a label across a support line.**
  Support was written to two places, so a clade in 699 of 1000 replicates
  (0.699) was labelled `0.70` and one at 0.949 `0.95`, on the line, while
  `n_supported`, `newick_supported` and the advisory counted it below. Each
  label is now the support itself, to at least two places and as many more
  as it needs (`0.699`, `0.914`); a value with two places is written as
  before (`0.70`, `1.00`).

- **`simulate_alignment` names every sequence as its tip, in a name
  `infer_tree` takes, or refuses the label.** A label IQ-TREE renames on its
  own (`x>y`, or a quoted `'x''y'`, simulated as `x_y`) came back as FASTA
  whose names were not `true_newick`'s tips, and one it keeps but
  `infer_tree` refuses (`a|b`, `a/b`) came back as FASTA that could not be
  fed back in. Tip labels are now letters, digits and `_ - .`, the names
  `infer_tree` takes; any other is refused before the engine runs, by name.

- **Ctrl-C stops the server, and an interrupted engine call leaves no
  scratch files.** SIGINT did not stop an idle stdio server: it ran on until
  stdin closed, then printed a `KeyboardInterrupt` traceback. SIGTERM during
  an engine call (how a client ends a server it has stopped waiting for)
  left piqtree's `piqtree_*` working directory, with IQ-TREE's checkpoint,
  log and trees for the caller's data, in `TMPDIR`, one per interrupted
  call. Both signals now remove that directory and end the process as the
  signal, without a traceback.

- **An unusable `out_path`, or an impossible `map_positions` query, is
  refused before MAFFT runs.** `align_sequences` aligned the whole input
  before refusing an `out_path` that already existed, was in a missing
  directory or was outside the roots; `map_positions(aligned=False)` did
  the same for a missing or unknown `sequence`, both or neither of
  `position` and `column`, or a position past the sequence's end. Each is
  known from the arguments alone and is now refused first.

- **A cancelled `infer_tree` stops at the next bootstrap replicate and frees
  the server.** MCP's `notifications/cancelled` cancelled the request, but
  the nonparametric bootstrap ran on a worker thread that cancellation could
  not reach, and its loop never checked. The call went on to run every
  remaining replicate under the engine lock, and every later call queued
  behind it, `compare_trees` included: on the test alignment, 199 more
  engine calls after a cancel at replicate 22 of 200. Now the replicate
  already inside IQ-TREE finishes and none starts after it. A replicate
  waits up to 10 ms, once, for a cancellation that has arrived but is not
  yet read; a call nobody cancels pays that per replicate.

- **A line the server logs while another call is inside the engine reaches
  stderr.** piqtree points fd 2 at `/dev/null` for the length of every engine
  call, and the SDK's log handler wrote to fd 2, so a schema rejection or a
  refusal logged meanwhile was lost. The handlers now write to a private
  duplicate of fd 2, as the stdio transport already does for fd 1.

- **`map_positions` on unaligned input, with MAFFT not installed, refuses
  in its own name.** The refusal said "align_sequences needs the MAFFT
  binary on PATH", naming a tool the caller never called. It now says
  "map_positions needs the MAFFT binary on PATH"; `align_sequences`'
  refusal is unchanged.

- **Two different clades no longer share one name when a tip label holds
  `|`.** Clade names join their tips with `|`, so with taxa `a|b` and `c`
  the clade {`a|b`, `c`} and the clade {`a`, `b|c`} were both named
  `a|b|c`. `compare_trees` listed that one name in both `only_in_a` and
  `only_in_b`, and `infer_tree` could write one clade's support onto
  another's node in `newick_with_support`. A tip name holding `|` or `'`
  is now written in single quotes inside a clade name (`'a|b'|c`), an inner
  `'` doubled; every other name is written as before.

- **`newick_supported` quotes tip labels as `newick` does.** It was written
  by hand with every label bare, so a tip `a_b` (which `newick` and
  `newick_topology` write as `'a_b'`) read back as `a b` under Newick's
  underscore-is-blank rule, and a label holding `(`, `,` or `:` broke the
  tree. It is now written by cogent3's own Newick writer, the one behind
  `newick`. Trees whose labels need no quoting are unchanged.

- **A root written `~/data` means the home directory's `data`, and a blank
  `--root ''` no longer opens the whole filesystem.** Roots set with `--root`
  or `PHYLOKIT_ROOTS` were not tilde-expanded, though tool paths are: from a
  client's JSON config, where no shell expands `~`, the root became
  `<cwd>/~/data` and every file under `~/data` was refused. And `--root ''`
  (a client config's `"--root", "${DATA}"` with `DATA` unset) was resolved
  to the server's working directory, which is `/` under many clients, so it
  confined nothing. Both sources are now resolved alike: `~` is expanded and
  a blank entry is dropped, so `--root ''` names no root and refuses every
  path, as a `PHYLOKIT_ROOTS` of only separators already did. A wholly blank
  or unset `PHYLOKIT_ROOTS` still means no policy.

- **A header's description no longer becomes residues when it holds a
  Unicode line boundary.** The FASTA reader split lines with
  `str.splitlines`, which also ends a line at vertical tab, form feed,
  `\x1c`-`\x1e`, U+0085, U+2028 and U+2029. Text pasted from a word
  processor or web page into a header (`>a sampled at<U+2028>GATTACA`) was
  cut there, and the rest of the description was prepended to the sequence:
  silently, when it was made of residue letters. Lines now end only at LF,
  CRLF or CR, so every tool reads such a header as one line.

- **A row with no residues is refused by name.** A row made only of gaps
  and missing data (`-`, `?`, `N` for DNA; `-`, `?`, `X`, `U` for protein,
  where IQ-TREE reads `U` as unknown) passed the input checks, and IQ-TREE
  then refused the whole alignment with "Some sequences (see above) are
  problematic", which named no row and reached an MCP caller as the bare
  line `Error executing tool infer_tree`. `infer_tree` and
  `select_substitution_model` now refuse it as an input error naming each
  such row, and `align_sequences` reports `ready_for_infer_tree: false` for
  one.

- **`simulate_alignment` simulates a tree with a one-child node.** A Newick
  node with a single child (`((a:0.1):0.05,b:0.1,...)`) was passed to IQ-TREE,
  which refused it ("Redundant double-bracket"), and the caller saw a bare
  crash. The node is merged into its child's edge (lengths summed) before
  simulating, and `true_newick` is the tree as merged.

- **`simulate_alignment`'s missing-branch-length refusal names edges as the
  caller wrote them.** An unlabelled internal edge was named `edge.0`,
  cogent3's own name, which is nowhere in the caller's Newick; it is now named
  by the tips below it, e.g. `(A,B)`.

- **`infer_tree` accepts the `+ASC` model that `select_substitution_model`
  names best.** On an alignment of variable sites only (a SNP alignment),
  ModelFinder adds IQ-TREE's ascertainment-bias correction to every model,
  so the selected model was e.g. `HKY+ASC`. piqtree's model parser has no
  such component, and `infer_tree` refused the selected model with
  "contains unexpected component". `+ASC` now reaches IQ-TREE and is fitted.
  On an alignment with invariant sites, IQ-TREE refuses `+ASC`, and that
  refusal now names the model and the fix (drop `+ASC` or remove the
  invariant sites) instead of surfacing as a crash.

- **Fixed substitution rates and state frequencies are checked as IQ-TREE
  reads them, before the engine runs.** Only non-finite values were refused
  before. Fixed values that IQ-TREE then refused or could not fit surfaced as
  a bare "Error executing tool", and some killed the server process.
  `infer_tree` and `simulate_alignment` now refuse, naming the model:
  - a rate count the model does not take (`GTR{1,2}`: GTR takes 5 rates, or
    6 to fix the G-T reference rate too);
  - a rate that is not a number (`HKY{1,x}`, `GTR{}`), which used to be
    refused as "could not convert string to float" with no model named;
  - a negative rate (`HKY{-2}`);
  - rates that leave some bases unable to exchange with the others, counting
    a rate under 1e-8 of the fastest as no link. IQ-TREE's likelihood
    underflowed on `GTR{0,0,0,0,0}` and `GTR{1e15,1,1,1,1}`, and
    `GTR{0,0,0,0,0,0}`, `JC{0}` and `GTR{1e14,1,1,1,1}` aborted the server
    process;
  - state frequencies that are negative, sum to 0, or do not match the
    model's state count (4 for DNA, 20 for protein).

- **A tab or other control character inside a sequence is refused instead
  of being read as a residue.** The character check asked cogent3's
  `is_valid`, which reads a byte below the alphabet's size as an alphabet
  index. So a tab inside a sequence line (`ACGT<tab>ACGT`) passed every
  check, and the engine received it as `S` (DNA) or `L` (protein); NUL
  became `T` or `A`. `infer_tree`, `select_substitution_model`,
  `align_sequences` and `map_positions` returned results for sequences the
  caller never wrote. Every control character (U+0000 to U+001F) is now
  refused as unrecognised, by name.

- **DNA `U` is read as `T` when counting signal and duplicates, as the
  engine reads it.** cogent3 stores DNA `U` as `T`, but the parsimony count
  treated them as two states and the duplicate check compared raw text. Rows
  differing only in T/U were reported as informative and as separate
  duplicate groups. An alignment the engine read as identical sequences was
  not refused, and `infer_tree` returned a tree for it. `alignment.n_parsimony_informative`,
  `duplicate_sequences` and the no-signal refusal now describe the alignment
  the engine receives. `alignment.duplicate_groups` takes an optional
  `moltype` (default `"dna"`).

- **Smaller fixes in `alignment.py`.**
  - `summarise({})` and `parsimony_informative({})` no longer leak
    `StopIteration` and `IndexError`; they return zeros.
  - The per-character cache is bounded. It used to keep one entry for every
    distinct character any caller sent, for the life of the server process.

- **`infer_tree` no longer fails now and then with `likelihood not found`.**
  piqtree reads a tree's log-likelihood by finding the final tree in IQ-TREE's
  list of candidate trees, comparing every branch length exactly. IQ-TREE
  reads the clock during its search, and the final tree's lengths sometimes
  differ from its candidate's in the last digits; piqtree then raised
  `IQ-TREE output is malformed, likelihood not found` for a search that had
  succeeded (about 1 search in 20 on one 6-taxon protein replicate, and one
  failed bootstrap replicate failed the whole call, as an MCP client's
  `Error executing tool infer_tree`). On that error the search is now run
  again and the log-likelihood is taken from the candidate with the final
  tree's topology. The same change fixes a bootstrap replicate whose
  resampled rows are all identical, which failed this way every time.

- **`map_positions` no longer takes 40 times its input in memory.** It built
  a list with one entry per column for every row to answer a question about
  one column: a 32 MiB alignment of two rows (the input cap) took 1.3 GB and
  3.3 s. It now counts gaps in place, 51 MB and 0.17 s for the same call, with
  the same answers. Called from Python, `map_column` also refuses `True` as a
  position or column (it was taken as 1) and accepts numpy integers (they
  were refused as out of range); refuses a `sequence` that is not a string
  by name, where a list raised a bare `TypeError`; says "No rows" for an
  empty alignment instead of "not all the same length"; and, asked for a
  position in a row of nothing but gaps, says the row has no residues
  instead of "position must be 1-0".

- **`simulate_alignment` returns one sequence per tip, or refuses the
  labels.** IQ-TREE reads a tip label its own way: it keeps letters, digits
  and `_-./|` and reads other punctuation as `_`. So two labels such as `a+b`
  and `a#b` (or `a+b` and `a_b`) came back as ONE sequence, and the
  alignment held fewer taxa than the tree; a label with a `,` in it
  (`'a,b'`) was read as two tips; and a label with a space, a non-ASCII
  letter or any of `():;[]` raised IQ-TREE's own error, which an MCP client
  received as `Error executing tool`. Each is now refused before the engine
  runs, naming the labels.

- **`compare_trees(trees_path=...)` reads a `;` inside a quoted label or a
  comment as part of the tree.** It split the file on every `;`, so a tree
  with a label such as `'a;b'` or a comment such as `[x;y]` was refused as
  "found 3" trees, although the same tree passed inline as `newick_a` was
  accepted. Quotes and comments are now read as the Newick parser reads them,
  and a file that ends inside an unclosed quote or comment is refused by
  name.

- **`align_sequences(out_path=...)` creates the file only once nothing else
  can fail.** It wrote the file and then asked MAFFT for its version; when
  that second call failed, the call failed with the file already written, and
  retrying it was refused because `out_path` already existed.

- **`PHYLOKIT_HEARTBEAT_S` set to `nan`, `inf` or a value above Python's
  thread-wait limit sends no heartbeat, and every call is answered.** Before,
  the server started and then every tool call failed while its engine work
  went on running. Values of 0 or less still turn the heartbeat off. A blank
  value means unset (15 s), as a blank `PHYLOKIT_ROOTS` does, and text that is
  not a number (`15s`) is refused at start by the variable's name; both ended
  the server with `could not convert string to float`, naming nothing.

- **Path arguments work when the server's working directory has been
  deleted.** Every `fasta_path`, `trees_path` and `out_path`, absolute ones
  included, raised a bare `FileNotFoundError` (`Error executing tool` to an
  MCP client), because the working directory was looked up to word a
  refusal. Absolute paths now work; a relative one is refused, saying there
  is no working directory to resolve it against.

- **A failed `out_path` write leaves no file behind.** A write that failed
  part way (a full disk, a file size limit) left the partial file at
  `out_path`, and the retry was refused as "already exists". The file is now
  removed, if the name still holds the file this call made, and the refusal
  says so. An `out_path` whose directory cannot be checked (a name too long)
  is refused with the reason instead of a bare `OSError`.

- **A `fasta_path` or `trees_path` file that starts with a UTF-8 byte order
  mark is read.** Files saved by Notepad or as Excel's "CSV UTF-8" start with
  one; it was read as the first character, and the FASTA was refused as not
  starting with `>`. A leading mark is now dropped; anywhere else it is
  still a character. A bad byte is still located by its offset in the file.

- **With no `--root`, a FIFO swapped in for a file after its check is
  refused, not read.** The file was checked by name and then opened by name;
  the open is now non-blocking and the descriptor is checked again.

- **A sequence name ending in a newline is refused by `validate`.** Its name
  pattern ended in `$`, which also matches before a final newline, so
  `validate({"a\n": ...})` passed. The tools were not exposed: their names
  come from `parse_fasta`, which splits lines, and `align_sequences` already
  used `fullmatch`. The agent QA benchmark's `--server-spec` check had the same
  gap and now refuses a spec ending in a newline.

- **`select_substitution_model` ranks by AICc as IQ-TREE does where AICc is
  undefined.** A model with n-1 or more free parameters (branch lengths count,
  so this is any short alignment of many taxa) was ranked under
  `criterion="AICc"` by its AIC, with no correction at all, so the most
  parameter-rich models won: on 12 taxa x 30 sites the AICc winner was
  GTR+F+ASC, 29 parameters, where IQ-TREE's ModelFinder chose JC+ASC. Such a
  model is now ranked by IQ-TREE's own value, AIC + 2k(k+1)/max(n-k-1, 1), so
  `best_by_criterion["AICc"]`, the deltas and `indistinguishable_from_best`
  agree with the engine. Its reported `aicc` is still `null`.

- **A fixed gamma shape or free-rate weight IQ-TREE would not use as given is
  refused.** `infer_tree` and `simulate_alignment` passed every finite value
  on, and IQ-TREE estimated a shape of 0 or less instead of fixing it (the
  result still named the model as written, e.g. `JC+G{-1}`), fitted a shape
  below 0.02 as 0.02, fitted a negative free-rate weight as a negative share
  of the sites, and on a very large shape (1e15 and up, measured) ran for
  minutes while holding the server's engine lock. A gamma shape must now be
  between 0.02 and 1e10, and free-rate weights and rates 0 or more; `+G` with
  no value still estimates the shape.

- **`select_substitution_model` checks `models` before ModelFinder runs.** A
  non-string entry or a non-list was first read after every model had been
  fitted, as a bare `TypeError`, and a bare string was split into letters.
  Each is now a `ValueError` naming the value, raised before the engine.
  MCP clients were shielded by the tool schema; Python callers were not.

- **Both bootstraps run on the declared `sequence_type`, not IQ-TREE's guess.**
  The ML search stated the type to IQ-TREE (`-st`); the bootstrap's replicate
  searches and the UFBoot2 run did not, so IQ-TREE worked it out from the
  characters. `infer_tree` on a protein alignment of only A, C, G and T with
  `model="LG"` failed with IQ-TREE's "File not found LG" (for the
  nonparametric method, after the full ML search), and a DNA alignment dense
  in IUPAC ambiguity codes failed with "Caught an unknown exception!". Both
  reached an MCP client as `Error executing tool` with no reason. Every
  engine call now carries the declared type.

- **A tip keeps the label it was written with.** cogent3 names tree nodes
  children first and reserves `edge` for unnamed ones, so a tip whose label an
  internal node took first (`((a,b)c,(c,d),e);`), or a tip named `edge`, came
  back renamed (`c.2`, `edge.0`). `compare_trees` then reported a taxon the
  caller never wrote and left the real one out of the comparison, and
  `simulate_alignment` returned a sequence named after it. The internal node
  is renamed instead; trees where no tip was renamed are built as before.

- **Text after a Newick tree's closing `;` is refused, not ignored.** The
  parser stops at that `;`, so `compare_trees` and `simulate_alignment` given
  two trees in one argument used the first and dropped the second unread.
  Whitespace and a repeated `;` after the tree are still accepted.

- **A non-numeric support value is refused under the argument's name.**
  `((a,b)x/y,c,d);` reached the caller as cogent3's bare `ValueError`, which
  did not say whether `newick_a` or `newick_b` held it.

- **`thin_information` is silent for a bootstrap result with no clade.**
  `diagnostics.collect` read a result's missing weakest support (`None`, no
  clade at all) as 0.0, so the advisory fired and said "at least one clade
  is unsupported" about a tree with none, against this changelog's own
  promise that it is suppressed whenever no clade is unsupported. No tool
  builds such a result (IQ-TREE returns a binary tree, which has a clade at
  four taxa); Python callers of `collect` could.

- **A Newick string that ends in `:` is refused by name.** `compare_trees`
  and `simulate_alignment` given a tree cut off after its last `:` (e.g.
  `((a,b),(c,d)):`) raised a bare `TypeError` from cogent3's parser, which an
  MCP client received as `Error executing tool` with no reason. It is now a
  refusal saying the `:` needs a branch length after it.

- **`simulate_alignment` refuses branch lengths IQ-TREE cannot simulate.**
  An infinite length, or a mean branch length of 10 or more, raised piqtree's
  `IqTreeError`, which an MCP client received as `Error executing tool`. A
  negative or NaN length was simulated as 0 while `true_newick` reported the
  value given, so the returned "true tree" was not the tree simulated. Each
  is now a refusal: non-finite and negative lengths are named before the
  engine runs, and IQ-TREE's own long-branch refusal is passed on with its
  mean. Any other engine error is still reported as one.

- **`select_substitution_model` refuses a `top_n` that is not an integer,
  before ModelFinder runs.** It was first read after every model had been
  fitted, where None, a string or a float raised a bare `TypeError`. It is now
  a `ValueError` naming the value; numpy integers are accepted, and values
  below 1 still return the best model alone. MCP clients were already
  shielded by the tool schema; Python callers were not.

- **`engine.reproducibility` refuses an unhashable `support_method` by name.**
  A list, set, dict or numpy array raised a bare `TypeError`
  (`unhashable type`) from the lookup instead of the module's `ValueError`
  ("no measured support drift for support_method ..."). Only Python callers
  could reach it: `infer_tree` checks `support_method` before calling it.

- **A lone surrogate in a sequence is refused as an unrecognised character.**
  The character check encoded each character as UTF-8 before asking cogent3,
  so a lone surrogate (what `errors="surrogateescape"` leaves for a byte that
  is not UTF-8) raised the codec's `UnicodeEncodeError` out of `infer_tree`,
  `select_substitution_model`, `align_sequences` and `map_positions` called
  from Python. It is now named in the usual "Unrecognised characters"
  refusal. MCP clients could not send one.

- **A tip label with an underscore is checked as written** (#51).
  `compare_trees` and `simulate_alignment` build the tree keeping an unquoted
  `_` as written, but checked its tips for repeats reading every `_` as a
  space. So a tree holding both `a_b` and `'a b'`, two different tips, was
  refused as naming `'a b'` twice, and a real repeat of `a_b` was refused
  under the name `'a b'`, which the caller never wrote. Both now read the
  labels the same way: the first tree is accepted, and the repeat is refused
  as `['a_b']`. Trees without an underscore in a tip label are unaffected.

- **A NaN in a model parameter no longer stops the server.** `infer_tree`
  and `simulate_alignment` passed a model such as `GTR{nan,1,1,1,1}` or
  `GTR+F{nan,0.2,0.3,0.4}` to IQ-TREE, which aborted the whole process, so
  every later call failed until the client restarted it. A fixed rate,
  frequency or shape parameter that is not a finite number (`nan`, `inf`,
  `1e999`) is now refused by name before the engine runs. Finite values are
  unaffected.
- **`compare_trees` caps the taxa two trees share at 1,000.** Its work and
  its reply grew with the square of that number, so a 47 KB pair of trees
  with 6,000 taxa took 18 s and 1.8 GB. Past the cap the call is refused;
  `capabilities` reports the cap as `limits.max_compare_shared_taxa`. A larger
  tree is still accepted when it shares at most 1,000 taxa with the other,
  since pruning it to those taxa is linear.

- **A model ModelFinder returns without a log-likelihood or parameter count
  fails `select_substitution_model` instead of vanishing from the ranking.**
  Such an entry was skipped without a word: a model named in `models` was
  missing from `ranking` while `restricted_to` still listed it, and the models
  left were ranked as if it had lost. It is now a RuntimeError naming the
  model and the field that is missing. piqtree 0.8.3 always reports both, so
  no result on the current engine changes; this guards a change in its output.

- **`infer_tree` fails when the engine's ML tree carries no log-likelihood,
  instead of reporting `log_likelihood: null`.** The rest of the result was
  returned as if the tree had been scored. It is now a RuntimeError that shows
  what the tree did carry. piqtree 0.8.3 sets the likelihood on every tree it
  returns, so no result on the current engine changes. The output schema still
  declares the field nullable; it is never null now.

- **With roots configured, a Linux host without /proc mounted is told why a
  path is refused.** The refusal said "this platform cannot report where an
  open file lives ... run on Linux or macOS", on Linux, and the error from
  reading `/proc/self/fd` was discarded. It now names that error and says to
  mount /proc; the refusal itself is unchanged.

- **`select_substitution_model` ranks protein models for an alignment
  declared protein, whatever its letters** (#51). piqtree passes IQ-TREE only
  the names and sequences, and IQ-TREE then guessed the type from the
  characters, so a protein alignment of A, C, G and T only (alanine, cysteine,
  glycine, threonine) was ranked against nucleotide models, and a DNA model
  was named best with no warning. The declared `sequence_type` is now passed
  to IQ-TREE (`-st AA` / `-st DNA`) for model selection and for the maximum
  likelihood tree. DNA results are unchanged: on the suite's DNA alignment,
  every model's log-likelihood is identical with and without the option.
  `infer_tree` on such an alignment still fails with IQ-TREE's
  "File not found LG": its bootstrap replicates call the engine from
  `bootstrap.py`, which does not yet pass the type.

- **A `seed`, `replicates` or `simulate_alignment` `length` that is not an
  integer is refused by name** (#55). Each check compared the value against
  its range before checking that it was an integer, so a string, `None` or a
  list raised a bare `TypeError`, a float such as `5.0` passed and then
  crashed inside piqtree, and `length=True` simulated one site. Each is now a
  `ValueError` that names the argument and the value given. numpy integers are
  still accepted. MCP clients were already shielded by the tool schema's own
  type check; this is for callers of the Python functions.
- **Progress values no longer repeat when beats are under 0.1 s apart** (#51).
  The heartbeat rounded the elapsed seconds it sends as each progress value
  to a tenth of a second, so with `PHYLOKIT_HEARTBEAT_S` below 0.1 two beats
  could carry the same value (0.1, 0.1, 0.2 at 0.05 s), where the protocol
  requires each to be larger than the last. The value is now the elapsed
  seconds unrounded. At the default 15 s interval only the decimals change.
  The message still gives whole seconds, now rounded once from the
  unrounded time, so 1.46 s reads "1 s" where it read "2 s".

- **MAFFT's 600 s cap now stops MAFFT, not only its launcher.** `mafft` is a
  shell script that runs the aligner as a child process. The cap killed the
  script alone, so the aligner kept running with no parent after
  `align_sequences` or `map_positions(aligned=false)` had already refused,
  and MAFFT's scratch directory, which holds a copy of every input sequence,
  was left in `$TMPDIR` after every timeout. MAFFT now runs in a process
  group of its own that is killed whole on the timeout or any other
  interruption, and its scratch directory is created inside the server's
  private temporary directory, which is removed after every call.

- **A `mafft` on PATH that cannot run is reported by `capabilities`.** A
  script whose interpreter was missing raised `FileNotFoundError`, and
  output that was not UTF-8 raised `UnicodeDecodeError`; either one made
  `capabilities` fail as a whole instead of filling `aligner_error`. Both
  are now an `aligner_error` there, and a MAFFT failure in `align_sequences`.

- **`align_sequences` keeps sequence names longer than 245 characters.**
  MAFFT truncates long names, so input the tree tools accept failed with
  "names or order were not preserved". MAFFT is now given numbered records
  and the names are restored by position.

## [0.10.0] — 2026-11-15

### Added

- **`--root DIR` confines the paths the server opens.** Until now
  `fasta_path`, `trees_path` and `out_path` reached any file the server's user
  could read, or any directory it could write to. Started as
  `phylokit-mcp --root /data/alignments` (repeatable; or `PHYLOKIT_ROOTS`,
  `os.pathsep`-separated), the server reads only files inside a root and
  creates `out_path` only inside one. `..` and symlinks are followed before
  the path is judged. A path outside is refused with the roots named, and the
  refusal is the same whether or not the outside file exists. The path is
  judged by name and again on the descriptor that was opened, so one
  re-pointed between the two is refused before anything is read or created.
  Off by default: without the flag or the variable nothing changes.

### Changed

- `phylokit-mcp` now reads its command line: `--help` prints usage, and an
  argument it does not know is an error (exit 2) where it used to be ignored.
  A client config that passes extra arguments to the server must drop them.

### Security

- `uv.lock` pins opentelemetry-api 1.45.2 (was 1.45.1) for GHSA-mf5v-w3w3-f6cg,
  fixed in 1.45.2. The lock is what checkouts and CI install; a `uvx` install
  resolves its own.

## [0.9.2] — 2026-11-13

### Fixed

- `select_substitution_model` without `models=` could name bare F81 the
  winner over JC at delta 0 with no warning, on data simulated under JC.
  ModelFinder scores a bare unequal-frequency name (F81, HKY, TN, GTR, TPM2u,
  ...) with equal frequencies, so each such model is ranked twice under two
  names. The `same_model_two_names` warning, which only a named `models=` set
  got, now also covers the default ranking: every pair with at least one name
  in the returned `ranking`. Twins are now matched to within 0.001
  log-likelihood units, not exactly: the engine scored F81 and JC 1e-6 apart
  on one alignment, and the exact match missed them in a named set too. The
  warning's message now names the twins ModelFinder produces.

- A path argument (`fasta_path`, `trees_path`, `out_path`) starting with
  `~name` for a user the host does not have reached the client as a bare
  "Error executing tool ..." with no reason: `expanduser` raises
  RuntimeError, which no clause caught. A path with a NUL byte gave
  CPython's "embedded null byte" without the argument's name. Both are now
  refusals that name the argument and say what to send instead.

- README: the headline table said "seed 1" for both steps; the alignments
  were simulated with seed 42 and inferred with seed 1. It now gives the tree
  and both calls, and a test reproduces the table. It also said the suite
  mocks no engine; a few tests script the engine's trees or model scores, and
  it now says which.

### Security

- `SECURITY.md` said the server "does not open caller-supplied file paths".
  It does: `fasta_path` and `trees_path` read, and `out_path` writes, wherever
  the server's user can, through `../`, absolute paths, `~` or a symlinked
  directory. The file now says what those arguments read, return and write,
  that nothing confines them, and how to deploy with that in mind. It also
  named v0.4.0 as the current release and said nothing caps alignment size;
  it now lists the caps.

## [0.9.1] — 2026-11-08

### Fixed

- `infer_tree`'s `conflicting_clades` listed clades of equal support in the
  order they were first counted. Within one replicate tree that order follows
  Python's hash seed, so two processes could return the same tie in a
  different order. Ties are now ordered by clade name, as the ML tree's
  `clades` already were.

## [0.9.0] — 2026-11-07

### Fixed

- `infer_tree(support_method="ufboot")` claimed its support drifts by at most
  0.15 between calls (0.8.1). Six runs on a GitHub runner moved one clade 0.16:
  the 0.15 was measured on one host, and the spread depends on the host. UFBoot2
  now reports `max_support_drift_within_process` and
  `max_support_drift_across_processes` as `null` (no bound), and its note gives
  the spreads seen instead. The nonparametric bootstrap's 0.05 is unchanged.
  A caller that does arithmetic on those two fields must handle `null`; that
  type change is why this is 0.9.0, not 0.8.2.

- `map_column` with `column=` and an unknown `sequence` listed the first 20
  names without the ` ...` that says more exist; the `position=` path already
  added it. One check now serves both paths.

## [0.8.1] — 2026-11-05

### Fixed

- `infer_tree(support_method="ufboot")` reported the nonparametric bootstrap's
  reproducibility claim: support drift up to 0.05, and a seed that fixes the
  resampling exactly. UFBoot2 support moves further, because IQ-TREE draws its
  replicates inside the clock-dependent search: on the test fixture, 48 fresh
  processes at one seed put one clade anywhere from 0.22 to 0.34. The claim is
  now per method: UFBoot2 reports `max_support_drift_*` 0.15 and
  `bootstrap_resampling_exact: false`, and its note says a clade near 0.95 can
  be called supported on one call and not the next. Freezing the clock makes
  UFBoot2 bit-identical too, so the clock is still the whole cause.

### Added

- **Field families for the agent benchmark** (`benchmarks/agent_qa/field_2026-10-24/`,
  `PREREG_2026-10-24_field-families.md`). Three families of 10 questions each:
  - long-branch attraction (P1);
  - clades reportable at 95%, scored by precision and recall against the true
    tree (P2);
  - unaligned indel-rich DNA to a tree and a homology map (P3).

  The truth comes from AliSim, and no question names a model. `run.py`
  gains `--questions` and `--dry-run`. The alt arm runs without web tools
  when the key says `alt_web: false`.

## [0.8.0] — 2026-10-26

### Added

- `infer_tree(support_method="ufboot")`: IQ-TREE's ultrafast bootstrap
  (UFBoot2, Hoang et al. 2018), 1000-10000 replicates, clades supported at
  0.95. On the field benchmark's 89-taxon alignment, 1000 UFBoot2 replicates
  took 83 s; one nonparametric replicate took 25-93 s. The default is still
  the nonparametric bootstrap, and `replicates` now defaults by method (100 or
  1000). `capabilities` lists both methods' limits and thresholds.
- Progress heartbeat: every tool sends `notifications/progress` every 15 s
  while it runs or waits for the engine lock, when the client sent a progress
  token. Claude Code aborted every silent 89-taxon bootstrap at 1822 s.
- `align_sequences(out_path=...)` writes the alignment to a new file (never
  overwritten) and returns its path in `written_to`, with `fasta` None, for
  clients that cannot write files. The tool is no longer marked read-only.
- `infer_tree` returns `newick_supported`, the ML tree with every clade below
  the method's own line collapsed, and `newick_topology`, the ML tree without
  branch lengths. On the field benchmark every miss of the revised server (10
  of 20) was a tree the agent re-typed from the output and broke.

### Fixed

- An in-process call (`mcp.call_tool`) has a Context with no request; the
  heartbeat raised on it after 15 s and left the engine call running on its
  helper thread, which broke the next calls' file descriptors. Such calls now
  get no heartbeat, and a heartbeat that fails to send fails the call only
  after the work has finished.

- The bootstrap module said piqtree 0.8.3 does not expose UFBoot support. It
  does, as `.support` on each internal node.

### Security

- `uv.lock` pins certifi 2026.10.23 (was 2026.7.22) for PYSEC-2026-4320, fixed in
  2026.10.18, and opentelemetry-api 1.45.1 (was 1.44.0) for CVE-2026-114603, fixed
  in 1.45.1. The lock is what checkouts and CI install; a `uvx` install resolves its own.

## [0.7.0] — 2026-10-19

### Added

- **Agent benchmark** (`benchmarks/agent_qa/`): 38 phylogenetics questions
  (sister taxon, Robinson-Foulds distance, homologous residue after
  alignment, lowest-BIC model, JC69 distance, parsimony-informative sites) on
  16-24 taxa, 800-1200 sites and 30-50-tip trees, given as files only. They
  are asked to Claude with no tools, with Read only (a control), with Python
  (piqtree, cogent3) + MAFFT + web, and with this server. The answer key comes
  from simulators written without the server or its libraries; deterministic
  scorer with per-category tolerance rules, tested in
  `tests/test_agent_qa_score.py`. Result: the server is not more accurate than
  the Python shell (36 vs 37 of 38 questions right in every run, p = 1), and
  takes 6.0x as long and costs 14.4x as much per question. Read only gets
  most answers right on three of the six kinds by hand. A pre-registered
  re-run on 2026-10-18 (624fc96, file-path inputs) cut the cost
  ratio to 1.26 (95% CI 1.04 to 1.55) at 36 vs 35 questions: a tie.
- **Work-count perf ratchet** (`benchmarks/perf/`): calls into the package,
  calls into piqtree and MAFFT launches per tool on fixed inputs, compared
  exactly with `baseline.json` in CI and in `tests/test_perf_ratchet.py`. A
  rise fails; a drop fails until locked in with `--update`; raising the
  baseline needs `--allow-increase`. Identical on Python 3.12, 3.13 and 3.14.
- **File-path inputs**: `fasta_path` on `infer_tree`,
  `select_substitution_model`, `align_sequences` and `map_positions`, and
  `trees_path` (a file of two trees) on `compare_trees`. Exactly one of the
  text and the path; the path must be a regular UTF-8 file of at most 32 MiB,
  and a relative path resolves against the server's working directory, which
  every refusal names. In the agent benchmark the inline payload was the
  server arm's cost: a median of 16,000 characters written into tool calls
  per question.
- **`map_positions`**: a residue's alignment column, and what every sequence
  holds there (its residue position, or the residues either side of a gap).
  `aligned=false` aligns with MAFFT first. All 4 wrong server answers in the
  agent benchmark were hand counts along an alignment.
- **`select_substitution_model(models=[...])`**: rank only the named models,
  all returned. JC69, K80 and HKY85 resolve to IQ-TREE names, and two names
  for one model (IQ-TREE's bare `F81` is JC) are flagged. The benchmark's
  server arm asked for `top_n` up to 300 to find four models, 15 KB of output.

### Fixed

- **Concurrent tool calls corrupted the process.** MCPServer runs sync tools
  in worker threads, and piqtree's engine wrapper chdirs into a temporary
  directory it deletes and redirects fds 1 and 2 for each call. Two calls in
  one client turn left the server in a deleted directory, and every later call
  failed. Tool calls now run one at a time under a process lock
  (`tests/test_concurrent_calls.py`).
- **`select_substitution_model` failed outright when ModelFinder's winner was
  a name piqtree cannot parse** (bare `K3Pu` on 2 of the benchmark's 8 model
  alignments: "Unknown substitution model"). The statistics are now read from
  IQ-TREE's raw output, checked equal to piqtree's own where its call works.

## [0.6.0] — 2026-09-26

### Fixed

- **`select_substitution_model` listed the best model as its own runner-up.**
  piqtree 0.8.3's `model_stats` repeats the best AIC, AICc and BIC models
  under `Model` object keys beside their string names, so the winner appeared
  up to three times in `ranking` and in `indistinguishable_from_best`, and
  `n_models_compared` counted the copies. Entries are now collapsed by name;
  two entries under one name with different statistics are refused.
- **The engine is IQ-TREE 3, not IQ-TREE 2.** piqtree 0.8 builds IQ-TREE 3
  (3.1.2 in 0.8.3). The engine name, README, citation metadata and NOTICE now
  say so, and CITATION.cff cites the IQ-TREE 3 and piqtree papers.
- `capabilities` and `infer_tree`'s `engine` now report `iqtree_version`
  beside `engine_version`, which is, and always was, piqtree's version.
- `infer_tree` and `select_substitution_model` docstrings: protein is accepted,
  and the model tool is `select_substitution_model`, not `select_model`.
- README: the model-selection example now states what the current fixture
  gives; the stale test count and the per-replicate timing, measured on an
  unstated host, are removed.
- SECURITY.md names the one subprocess (MAFFT, for `align_sequences`: argument list, no shell,
  fixed options, timeout) instead of claiming there is none, and drops the personal email.

## [0.5.1] — 2026-09-23

### Fixed

From the 2026-09-22 MCP-server bug audit.

- **`reproducibility.deterministic_across_processes` is now `false`, because it
  is.** Fresh processes given the same request and seed return branch lengths
  and a log-likelihood that differ in the trailing digits; the old claim rested
  on a test that compared support values only. The cause is IQ-TREE reading the
  wall clock during its search — freezing `gettimeofday()` alone makes every
  run bit-identical — and piqtree exposes no way to take the clock out (threads
  were already 1 and the seed does reach the engine). The same mechanism
  explains the within-process drift, so the note no longer blames `rand_seed`.
  New field `max_support_drift_across_processes`; the cross-process test spawns
  fresh processes and compares newick and log-likelihood, with a frozen-clock
  positive control.
- **Input errors raised by cogent3 or piqtree now reach the caller as refusals
  with their reason**, instead of a bare `Error executing tool <name>`. The
  refusal wrapper still converts only `ValueError` — a `TypeError` or
  `RuntimeError` is also what a real bug raises — so the errors are classified
  where the input is parsed: `to_cogent3` turns cogent3's `AlphabetError` into
  `AlignmentError`, a new `parse_newick` turns `TreeParseError` into
  `TreeInputError`, and seed and model checks run before the engine.
- **`validate()` accepts exactly the characters cogent3 accepts**, asked of
  cogent3 rather than restated. The hand-written sets let `.` (DNA) and `*`,
  `.`, `J`, `O` (protein) through to a crash inside the engine.
  `align_sequences` uses the same alphabet, so a stop codon is refused up front
  (with a hint) instead of aligned into output `infer_tree` could not read.
- **`ready_for_infer_tree` is `infer_tree`'s own input checks run on the
  aligned output**, not a taxon count. It said `true` for output that
  `infer_tree` refuses; a new `infer_tree_would_refuse` warning carries the
  reason.
- **A Newick string that names a tip twice is refused.** cogent3 silently
  renamed the repeat (`a` → `a.2`) and `compare_trees` computed a distance over
  a taxon that does not exist. Unnamed tips are refused too.
- **`simulate_alignment` summarises protein as protein.** The molecule type now
  comes from the model (piqtree's own classification); an `LG` simulation was
  summarised in the DNA alphabet (3 informative sites instead of 48).
- **`simulate_alignment` enforces the 4-200 taxon range `infer_tree` accepts,
  and refuses a tree with a missing branch length**, which silently produced
  identical sequences.
- **`seed` must be 0 to 2**31-1, checked before any engine work** in
  `infer_tree`, `select_substitution_model` and `simulate_alignment`. A larger
  seed was a masked pybind `TypeError`; a negative one was refused by numpy only
  after the full ML search. `replicates`, the model's molecule type (`LG` on
  DNA was IQ-TREE's "File not found LG") and `criterion` are also checked
  before the engine runs.
- **`serverInfo.version` carries the package version.** It was `""`.

## [0.5.0] — 2026-09-18

### Added

- **`align_sequences`: the step before `infer_tree`.** The server refused ragged
  input and told the caller to align it somewhere else. It now runs MAFFT
  (`--auto --thread 1 --preservecase --inputorder`, with `--nuc` or `--amino`
  passed from the declared `sequence_type` so MAFFT never sniffs the molecule
  type either) and returns FASTA that `infer_tree` and
  `select_substitution_model` accept unchanged, with the same alignment summary
  and advisories the other tools return.
  - MAFFT is a system binary, not a wheel, so it is found on `PATH` at call
    time. Without it the five tree tools work as before, `capabilities` reports
    `aligner_version: null`, and `align_sequences` returns a refusal naming the
    install command. An installed MAFFT that prints nothing or hangs on
    `--version` is reported in `aligner_error` instead of failing `capabilities`. CI installs it through `scripts/guardrails-setup.sh`, the
    hook the template's guardrails workflows already look for, so `ci.yml` and
    `guardrails.yml` share one install step.
  - Sequences reach MAFFT through a file in a private temporary directory and
    the command is an argument list; nothing caller-supplied is on a command
    line. 2-200 sequences of at most 100,000 residues (the existing caps), a
    600 s wall-clock cap reported as a refusal, names held to the Newick-safe
    set the tree tools require.
  - Two things MAFFT does silently are checked rather than trusted. It exits 0
    on a single sequence and returns it unchanged, so the count check is made
    here. And it strips gap characters and lower-cases nucleotides in its input
    without saying so, so gapped input is refused up front and every output
    row, degapped, must equal its input sequence — with names and order
    unchanged — or the call fails.
  - The known-answer control plants a 12-base deletion and a 9-base insertion
    in a 120-base ancestor, chosen so neither indel can slide a column at equal
    score, and asserts the gaps come back in exactly those rows and columns. End
    to end, sequences cut from a simulated alignment are refused by `infer_tree`,
    aligned, accepted, and recover the true topology. Replacing MAFFT's output
    with right-padding — the cheapest thing that produces equal-length rows —
    fails both: the columns are wrong and the tree comes back at RF 4.
    Thirteen mutants added to `docs/mutate.sh` (11-23), all killed.
  - A two-sequence alignment is returned, flagged `ready_for_infer_tree: false`
    with a `too_few_taxa_for_a_tree` advisory, since the tree tools need four.
  - A MAFFT crash (non-zero exit, output that is not FASTA, altered residues) is
    a `RuntimeError` carrying MAFFT's stderr. Under the refusal boundary that is
    a crash, so it is masked to the model and lands in the server log, as the
    SDK intends for anything that is not an anticipated refusal.
  - Cite MAFFT when this tool produced the alignment: Katoh & Standley 2013,
    doi:10.1093/molbev/mst010 (added to `CITATION.cff` references).

### Changed

- The ragged-alignment refusal now points at `align_sequences` instead of
  saying the server does not align.
- `docs/mutate.sh` sets `PYTHONDONTWRITEBYTECODE=1`: a same-size source swap can
  leave bytecode that still runs as the mutant after the restore.

- **mypy is declared, configured and gated in CI.** It was none of those things,
  which meant `uv run mypy src` picked up an ambient install that could not
  resolve this project's dependencies, and reported eight failures that were
  mostly artefacts of running it wrong — `mcp` "not found" while importing fine
  at runtime, and `ToolAnnotations(read_only_hint=...)` flagged as a bad keyword.
  That last one is correct code: the MCP types set a camelCase `alias_generator`
  with `populate_by_name`, so the field IS snake_case and only the wire format is
  camelCase. Without the pydantic plugin mypy reads only the alias signature, and
  "fixing" the source to match would have pushed a wire spelling into Python to
  satisfy a checker that was mis-modelling it. Now: mypy in the dev group,
  `[tool.mypy]` with the pydantic plugin, `python_version` matching
  `requires-python` (3.12 — checking at 3.11 made mypy fail to *parse* piqtree,
  which uses PEP 695 syntax), and `ignore_missing_imports` scoped to `cogent3.*`
  alone rather than set globally, so it cannot swallow a real resolution failure
  the way it would have swallowed the `mcp` one.

### Fixed

- **Removed a stale `type: ignore[typeddict-item]`** that `warn_unused_ignores`
  surfaced. The four others in the file were each checked by removal and are
  load-bearing — dropping any one produces an error, so this was the only dead
  suppression rather than the tidiest-looking one.

- **Refusals reach the calling agent again under mcp >= 2.1.** mcp 2.1.0
  (python-sdk #3314) treats any exception other than `ToolError` as a crash:
  the model sees only `Error executing tool <name>` and the reason stays in the
  server log. Every refusal this server raises on purpose is a `ValueError` — a
  ragged alignment, an unknown criterion, too few replicates — and its message
  is the product; under 2.0 the text went through regardless, so nothing in the
  server said so. Each tool is now wrapped at registration to re-raise those as
  `ToolError`. The tool functions keep raising their own types for the unit
  tests that import them directly, and a genuine crash stays masked as the SDK
  intends. `test_a_ragged_alignment_surfaces_as_a_tool_error_not_a_crash`
  matches the refusal TEXT at the tool layer, which is what makes it able to
  fail at all: asserting only that the call errored is byte-identical whether
  the reason survived or was masked.

### Added

- **A guard that the refusal boundary covers every tool, not just the one under
  test.** The wrapper is applied by hand at each registration, and the text
  assertion above pins a single tool — it passes unchanged on the day a sixth
  tool is registered without the wrapper, which is the same bug returning with
  no failing test. `tests/test_refusal_boundary.py` reads the tool registry off
  the built server and asserts every registered callable came out of
  `_surfaces_refusals`, identified by code object rather than by `__wrapped__`
  or `__name__` — `functools.wraps` copies the wrapped function's name onto the
  wrapper, so neither of those can tell the boundary from any other decorator.
  Reading the registry rather than parsing the source keeps the guard valid for
  either registration shape. A second test asserts both directions in one place:
  a refusal converts, and a genuine `TypeError` still propagates unmasked, so an
  over-broad `except` cannot pass by destroying the SDK's crash signal.

## [0.4.0] — 2026-08-02

### Changed

- **The server is built by a `build_server()` factory instead of a module-level
  singleton.** `phylokit_mcp.server` no longer constructs an `MCPServer` at import
  time, so importing the module has no side effect and a test that needs a server
  gets its own. This matches `breedsim-mcp` and `plantcv-mcp`, which already did
  it; this package and `ldraw-mcp` were the outliers.

  **The tool functions stay at module level** and are registered inside the
  factory. The sibling servers nest their tool definitions instead, which they
  can do because their tools are thin wrappers over logic living in other
  modules. Here the tool functions *are* the implementation and are unit-tested
  by direct import, so nesting them would put the logic out of reach. Registering
  rather than nesting keeps both properties and collects the whole tool surface
  in one readable block.

  Two tests pin the property, because otherwise nothing stops the singleton
  returning: one asserts two calls yield distinct, **fully populated** servers,
  and one asserts the module has no `mcp` attribute. Both were seen to fail
  against deliberate mutants — a reintroduced module-level singleton, a cached
  factory, and a factory that registers no tools. That third mutant is why the
  first test checks the tool surface: `a is not b` alone passes for two empty
  servers.

  Verified from an installed wheel, not just in-repo: 5 tools registered and the
  `phylokit-mcp` console script still resolves.

- `_READ_ONLY` now uses the snake_case `ToolAnnotations` spellings, matching the
  sibling servers. **This is cosmetic, not a fix** — measured, the camelCase
  aliases build an equal object with the same `read_only_hint` attribute.

### Added

- **Community-health and repo-hygiene files, matching the standard set by
  `data-aggregator-mcp` and `plant-genomics-mcp`.** An earlier parity audit
  compared this repo only against `ldraw-mcp`, which is itself thin on these, so
  the whole tier went unnoticed: `CONTRIBUTING.md`, `SECURITY.md`, issue forms
  (bug report + feature request + a config pointing security reports at private
  advisories), a pull-request template, `.editorconfig`, `.mcp.json`, `glama.json`,
  a CodeQL workflow, and a Dependabot config.

  **Dependabot uses the `uv` ecosystem, not `pip`.** This is a uv-locked project;
  the pip ecosystem would update `pyproject.toml` and leave `uv.lock` stale, which
  CI installs with `--frozen` and would fail on. Dependabot's native uv support
  reads both together.

  `CONTRIBUTING.md` and `SECURITY.md` were added to the sdist allow-list.
  hatchling's allow-list drops anything unlisted **silently** — verified with
  `tar tzf` on a real build rather than assumed, the same way a `NOTICE` was
  previously found missing.

  `SECURITY.md` documents this server's actual trust boundary: inference runs
  in-process through piqtree with no subprocess and no shell, alignments arrive as
  inline data rather than filesystem paths, and the realistic risk is resource
  exhaustion rather than code execution.

- **A "Configure your MCP client" section in the README.** This server had none at
  all — the one section an MCP server's README cannot do without. It notes that
  `uvx` must resolve a Python 3.12+ interpreter, since that is piqtree's wheel floor.

- **README gained a Glama badge**, verified HTTP 200 with a bogus name as a
  negative control.

- **`project.urls` gained `Changelog`.**

- **`server.json` is validated against the registry's own published schema.**
  `breedsim-mcp` v0.4.0 was tagged, uploaded to PyPI and GitHub-released before
  the MCP registry refused it with a 422: its description had grown past a
  100-character cap that nothing local measured. The publish workflow is the only
  thing that checks registry constraints, and it runs on tag push — after the
  version is already burned. This server's description is 83 characters and would
  have passed, but nothing here was measuring it either.

  Rather than copy the one constant, the check validates the whole document
  against the dated `$schema` `server.json` already declares, which is the
  registry's own statement of what it accepts. That covers the four other length
  caps and the required-field list as well. The schema is vendored at
  `tests/server.schema.json` rather than fetched, keeping the suite offline and
  deterministic, and a test asserts the vendored copy's `$id` still matches the
  declared `$schema` so the pin cannot drift silently.

  Verified by mutation rather than assumed: an over-long description was written
  into the real `server.json` and the suite watched to fail on it, with a
  non-length failure (a missing required field) and an in-test positive control
  so a validator that raised on everything could not read as a working guard.

## [0.3.0] — 2026-08-01

### Added

- **Protein alignments.** `infer_tree` and `select_substitution_model` take
  `sequence_type="protein"`; piqtree has supported protein models all along
  (`available_models('protein')`) and this server refused them at the door.

  **The molecule type is declared, never inferred.** An alignment of only A/C/G/T
  is a perfectly valid protein alignment — alanine, cysteine, glycine, threonine
  — so no amount of sniffing can separate the two cases. Guessing wrong fits a
  nucleotide model to protein data and returns a tree, a likelihood and bootstrap
  support, all wrong and none complaining. A test pins that ambiguity by
  validating the same alignment successfully under BOTH types.

- **Topology recovery is now checked against a known simulated tree.** Sequences
  are evolved along a tree this server never sees, and inference is asserted to
  recover it. Every prior test compared the server against itself, so a change
  that broke inference consistently would have kept them all green.

  It ships with BUILT-IN NEGATIVE CONTROLS, and they earned their place
  immediately: a blinded Robinson-Foulds comparator — one that had stopped
  looking at the trees at all — was caught by the controls while the primary
  "we recovered the tree" assertion passed happily, because RF = 0 reads as
  perfect recovery whether you compared the right things or nothing at all.

- **Every tree states the engine that built it and the units of its branch
  lengths.** `engine` carries the piqtree/IQ-TREE version and
  `branch_length_units` is `"substitutions per site"`. Newick carries bare
  numbers, and reading those as time or as percent divergence gives a confidently
  wrong answer; the units are not recoverable from the string. The engine version
  was previously reachable only via the separate `capabilities` call, so a saved
  tree was not self-describing — and a test asserts the two agree, because two
  sources that can disagree are worse than one.

### Fixed

- **A signal-free alignment now gets a diagnosis instead of an internal error.**
  Four identical sequences reached IQ-TREE, which cannot fit a likelihood and
  failed inside piqtree with `IQ-TREE output is malformed, likelihood not found`.
  That message is upstream's and describes a PARSING failure, so a caller reads it
  as this server being broken and retries — when the real answer is that the data
  support every topology equally and no retry will change that. The condition is
  knowable before the call, and is now checked there.

  The check is deliberately NOT part of `validate`. That function answers "is this
  a well-formed alignment", and a signal-free alignment is perfectly well formed;
  `select_substitution_model` and the molecule-type checks have legitimate reasons
  to accept one. Putting it in `validate` broke two existing tests whose minimal
  fixtures were correct — the check was in the wrong layer, not the tests.

- **Branch lengths pinned at the optimiser's ceiling are now flagged.** Saturated
  data drive IQ-TREE to its upper bound of 10 substitutions per site, and lengths
  of `9.9999989` were returned unremarked, indistinguishable from a measurement.
  A `saturated_branch_lengths` advisory now names them and states the number is a
  FLOOR rather than an estimate. The support warnings were already good; a
  degenerate FIT had no equivalent.

- **`parsimony_informative` counted states from a hardcoded `ACGTU`.** On a
  protein alignment that scores every site as uninformative, so the
  `thin_information` advisory would have refused valid protein data while
  appearing to have measured it. The alphabet now follows the declared molecule
  type. This was latent rather than user-visible before, because protein input
  could not get that far.

## [0.2.2] — 2026-07-31

### Added

- **Zenodo archival.** This release exists to be archived: the Zenodo↔GitHub
  integration mints a DOI from the tag's tarball, and the previous tag predated
  `.zenodo.json` and `CITATION.cff` entirely — those files were added after it was
  cut. Zenodo archives the tag, not the default branch, so a release was the only
  way to get the metadata into an archived snapshot.

### Changed

- **`.zenodo.json` now uses Zenodo's lowercase licence identifier**
  (`gpl-2.0-only` rather than `GPL-2.0-only`). That is the canonical spelling —
  `zenodo.org/api/vocabularies/licenses/<id>` returns 200 for the lowercase form
  and 404 for the SPDX-cased one. See the correction below: it fixed nothing.

### Correction — added after this release was published

This release was originally described here as **fixing** a defect in which the
SPDX casing "silently dropped the licence from the published record". **That was
wrong, and the entry is corrected rather than quietly deleted.**

Zenodo normalises the licence identifier on ingest. The sibling `ldraw-mcp`
archived with `"MIT"` still in place and its record reads `license: mit-license`;
this project's record reads `license: gpl-2.0-only`. The licence was never dropped.

The apparent evidence was two of my own measurement errors, both the same
mistake — probing a proxy instead of the artifact:

1. Querying the licence **vocabulary endpoint** and treating a 404 there as what
   the ingest accepts. It is not; the ingest normalises casing.
2. Reading the **RDM-era field names** (`rights`, `subjects`,
   `creators[].person_or_org`) against an API endpoint that returns the **legacy**
   shape (`metadata.license`, `metadata.keywords`, `creators[].orcid`). Every
   field reported as absent was present throughout.

What remains true is the reason this release exists: the previous tag predated
`.zenodo.json` and `CITATION.cff`, and Zenodo archives the **tag**, not the
default branch. DOI: [10.5281/zenodo.21713871](https://doi.org/10.5281/zenodo.21713871).

### Notes

No functional change. Tools, guards and dependency pins are identical to 0.2.1.

## [0.2.1] — 2026-07-31

### Added

- **Published to the official MCP registry** (`io.github.musharna/phylokit-mcp`)
  via `server.json` and an OIDC workflow, so the server is discoverable from MCP
  clients and directories rather than only from PyPI.

  This needed a release rather than a docs commit. The registry proves PyPI
  ownership by finding an `mcp-name` marker in the package README **as published
  to PyPI**, and PyPI captures `long_description` at release time — so a marker
  sitting on `main` verifies nothing. It is the same mechanism that kept
  `plantcv-mcp`'s "Not published to PyPI" line live on its project page after the
  fix had merged.

- **`tests/test_registry_metadata.py`.** `server.json` states the version in
  three places and nothing else makes them agree with `pyproject.toml`; a stale
  one is rejected by the registry during a release, after the version is spent.
  The README marker is checked against the name `server.json` declares, since
  that exact string is what the registry greps for.

  `server.json` also declares `OMP_NUM_THREADS` and `MKL_NUM_THREADS`, which this
  server pins for reproducibility — a caller overriding them silently loses the
  determinism the tool reports.

### Notes

No functional change. Tools, the mandatory bootstrap and dependency pins are
identical to 0.2.0.

Running the real `mcp-publisher validate` against `server.json` is what caught a
100-character cap on `description` in the sibling `breedsim-mcp` — a constraint
no schema read surfaced, and one that would otherwise have failed the publish
after the version was already on PyPI. The workflow validates before
authenticating for that reason.

## [0.2.0] — 2026-07-30

### Changed

- **Migrated to `mcp` 2.x.** `mcp.server.fastmcp` no longer exists in 2.0.0, but
  `FastMCP` was **renamed, not removed** — it is now
  `mcp.server.mcpserver.MCPServer`, the same class with the same decorator and
  the same `annotations` / `structured_output` kwargs. `ToolError` moved to
  `mcp.server.mcpserver.exceptions`; `mcp.types.ToolAnnotations` did not move.

  The dependency moves to `mcp>=2,<3` rather than widening to `<3`. This package
  imports `mcp.server.mcpserver`, which does not exist in 1.x, so a range
  spanning both majors could resolve to a version that cannot import the server.
  The old 1.28.1 floor was a security floor, not a feature one, and every 2.x
  release is above it.

- **`mcp.types` field names went camelCase → snake_case** (`inputSchema` →
  `input_schema`). This touched a test assertion, not the server.

### Fixed

- **`__version__` is read from installed metadata instead of restated.** It was a
  literal beside a `pyproject.toml` version, with nothing enforcing agreement.
  They agreed here — but `plantcv-mcp` shipped 0.2.0 reporting `"0.1.0"` from
  exactly that arrangement, so this is a latent form of a defect that has already
  shipped elsewhere.

  There was no version test at all; `tests/test_version.py` now compares the
  reported version against what `pyproject.toml` declares. Deliberately not
  against `importlib.metadata`, which is what `__version__` now reads _from_ —
  asserting those agree would compare a value to itself. Confirmed to fail on a
  reintroduced literal before being kept.

## [0.1.0] — 2026-07-30

Phase 1. Phylogenetic inference over MCP, driving IQ-TREE 2 through piqtree 0.8.3.

### Added

- **The structural rule: `infer_tree` will not return a bare topology.** It
  always bootstraps and always reports per-clade support. There is no flag to
  skip it, because the failure this server exists to prevent is a confident tree
  from data that does not support one.

  Measured on alignments simulated from a known 7-taxon tree: at 300 sites
  inference recovers the truth exactly with every clade at 1.00, while at 60
  sites it returns a tree containing a clade that does not exist (`C,D,G`) and
  missing one that does (`E,F,G`) — RF 2 from the truth. Both are fully resolved
  Newick strings of the same shape. The only thing distinguishing them is that
  the false clade carries **0.57** support against 0.80–1.00 for the true ones.

- **Bootstrap support computed in-server** (Felsenstein 1985), because piqtree
  0.8.3 runs `bootstrap_replicates` but does not expose the values: internal
  nodes come back carrying only `mprobs`, node names are `edge.N`, and nothing
  is written to disk.

  Computing it here has a benefit worth keeping regardless — the full split
  frequency distribution is available, including **conflicting clades**: groups
  the data support at ≥0.70 that are absent from the reported tree. A
  support-annotated Newick string cannot express those, because such a clade has
  nowhere to attach, so the standard output format drops them silently.

- **Model selection with the runners-up.** `select_substitution_model` ranks
  every candidate with ΔAIC/AICc/BIC rather than naming a winner. On a 400-site
  alignment simulated under **JC**, the AIC winner is **F81** — a model the data
  were not generated under — with several models inside the conventional ±2
  margin. A winner without its margin is a claim the numbers do not support.
  The server also reports whether the three criteria agree.

- **Length and evidence reported separately.** `n_parsimony_informative`
  alongside `n_sites`, since a long alignment of near-identical sequences
  supports nothing. Sites where only one taxon differs are excluded — they carry
  no topological signal, and counting them would overstate the evidence.

- **`compare_trees` compares splits, not strings.** The same topology has many
  valid Newick representations, so string equality answers a different question
  from the one a caller means.

- **`simulate_alignment`** — generate sequences along a specified tree, so the
  true answer is known. This is the positive control for everything else here,
  and it is what the test suite is built on.

- Five MCP tools with typed returns and read-only annotations, six advisories,
  62 tests against real IQ-TREE with no mocked engine, and
  `docs/MUTATION-CHECKS.md` recording ten mutants.

- **A real-process protocol test.** The server is launched as a subprocess and
  driven with JSON-RPC over stdio, because every other test calls the tool
  functions in-process and would miss a broken entry point, a crash during tool
  registration, or anything written to stdout at import — which would corrupt
  the JSON-RPC stream. Confirmed to fail when the entry point is removed.

### Notes

- **Reproducibility is reported, not claimed.** Across fresh processes the same
  request reproduces byte-identically. Within one long-lived process it does
  not: passing the same `rand_seed` does not fully reset IQ-TREE's internal
  state — the same tree built three times gave call 1 == call 2 but call 3
  different. Measured over six repeated 50-replicate calls, three of four clades
  were bit-identical and one moved 0.02, one replicate flipping, well inside the
  bootstrap's own sampling error. An earlier version returned `reproducible:
true`, which a caller would reasonably read as a promise it could not keep.

- **The `thin_information` advisory explains rather than predicts.** It fired
  once on a tree whose every clade sat at 1.00 support, because 7.3 informative
  sites per taxon was below a threshold picked a priori. Where a bootstrap has
  run, support has been _measured_, and a proxy that disagrees with the
  measurement is simply wrong; the advisory is now suppressed whenever no clade
  is unsupported. No choice of threshold fixes that class of error, since the
  proxy and the measurement are different quantities.

- **Licensed GPL-2.0-only**, and the "only" is load-bearing: piqtree declares
  `GPL-2.0-only`, which is incompatible with GPL-3.0, so the distributed
  combination cannot be GPL-3. cogent3 is BSD and imposes nothing.

- Tool functions are synchronous. The bootstrap is CPU-bound and IQ-TREE holds
  process-global state; serialising calls keeps concurrent invocations from
  interleaving inside the engine.

- Threads are pinned to 1 before piqtree is imported, since IQ-TREE reads
  `OMP_NUM_THREADS` when its pool initialises and setting it afterwards is a
  no-op that looks like it worked.

### Not included

Protein and codon models, aLRT / approximate-Bayes / UFBoot support measures,
rooting and divergence-time estimation, ancestral state reconstruction,
partitioned models, and tree rearrangement tests.
