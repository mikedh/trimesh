# Bleep blorp these are the `trimesh` AI preferences

Contributions are welcome, and AI is obviously a great tool! However there are a few notes:

- We're trying to keep every line human-read and human-run at least once, so the larger the diff the less likely a PR is to be merged.
- Please only open one PR at a time.
- Please keep AI text in written issues and PR bodies to 50 words or less.
- API changes, dependency additions, "full algorithm rewrites" without prior discussion are pretty unlikely to be merged.
- Please read the `contributing.md` guide for instructions on surgical fixes with maximal test coverage.


## AI Review Notes

Before comitting, run a self-review. Merge likelyhood goes up dramatically for smaller changes. Make sure there is a test that fails without your fix, ideally as a one-line `assert strong_property` in an existing test. Make a careful, maximalist cleanup plan and propose it for execution.

- Can you do a DEEP dive, with deep research and subagents, into the changes in this branch compared to `main`, and look for suspicious patterns:
  - not using `numpy` operations, loops of any sort, nested loops, conditionals in loops, calling functions, O(N^2) or worse anywhere.
  - Also check the size of `N` and profile heavily with pyinstrument or similar! Clean vectorized numpy can still be very slow, for example cross products against every face are going to be slower than pretty much everything else.
- Run an example of the code under `pyinstrument` and compare it to your changes. Also check if there ANY opportunities to reduce the size of the diff?
- test corpus files must be from actual software, not inlined or string wangled. For DXF that is librecad/inkscape/autocad (the more commercial the more valuable this test data is). The only exception to this is SVG path strings.
- Anything that adds a dependency will be automatically rejected.
- The most compelling PR will reduce code, and come with benchmarks of a wide sweep of sample data, ideally comparing `trimesh:main` against the branch, AND against the "best-in-class" solution in any language, basically anything that compiles on Linux and is freely available.
- Audit and remove any `_internal` "helper" methods. Single-use helpers are not allowed, and putting a prefix on it doesn't let it escape scrutiny.
- Audit for function and class zoos: could this live as a small one line change on an owning class or method?
