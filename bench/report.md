# LiveCodeBench model comparison

```

run                                                                    model                                                    harness    test  scenario  SCORE  problems  n  bundle  cap        trunc%  when-complete  easy   medium  hard   hardest  code  math  science  reading  prefill-tok/s  gen-tok/s  gen-min  sample        date      
-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
qwen38-flash-next-q2-harness                                           unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL               yes        slow  codegen   73.0   100       1  -       16384      29.0    98.6           96.8   97.2    24.2   -        -     -     -        -        365.8          18.3       751.8    d46433bd9f02  2026-09-23
qwen38-flash-next-q2-noharness                                         unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL               no         slow  codegen   69.0   100       1  -       16384      31.0    97.1           100.0  86.1    21.2   -        -     -     -        -        243.7          18.1       686.1    d46433bd9f02  2026-09-24
zz-mix-cg2025-cap32k-harness                                           unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL               yes        slow  codegen   50.0   14        1  -       32768      50.0    71.4           100.0  100.0   36.4   44.4     -     -     -        -        90.3           16.8       301.4    ed62141d80cf  2026-09-27
zz-mix-cg2025-harness                                                  unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL               yes        slow  codegen   40.0   20        1  -       16384      70.0    100.0          100.0  66.7    26.7   30.0     -     -     -        -        189.8          18.0       271.2    ed62141d80cf  2026-09-27
unsloth-Qwen3.8-Flash-Next-GGUF-UD-IQ4_XS-exec-harness                 unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS                yes        fast  exec      100.0  100       1  -       16384      0.0     100.0          100.0  100.0   100.0  -        -     -     -        -        61.8           14.5       56.0     d29d79fc371c  2026-09-26
unsloth-Qwen3.8-Flash-Next-GGUF-UD-IQ4_XS-exec-noharness               unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS                no         fast  exec      100.0  100       1  -       16384      0.0     100.0          100.0  100.0   100.0  100.0    -     -     -        -        63.0           15.0       61.4     f96d1cedd828  2026-09-26
zz-bundle4-exec-harness                                                unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS                yes        fast  exec      100.0  40        1  x4      16384      0.0     100.0          100.0  100.0   100.0  -        -     -     -        -        31.7           13.5       170.5    3dd1f120ed86  2026-09-28
zz-hd-exec-harness                                                     unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL               yes        fast  exec      100.0  60        1  -       16384      0.0     100.0          -      100.0   100.0  100.0    -     -     -        -        197.5          18.6       96.3     a784281ba2c2  2026-09-26
zz-mix-exec-harness                                                    unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL               yes        fast  exec      100.0  10        1  -       16384      0.0     100.0          100.0  100.0   100.0  100.0    -     -     -        -        186.9          18.2       28.1     60bf18eca65a  2026-09-26
unsloth-Qwen3.8-Flash-Next-GGUF-UD-Q2_K_XL-exec-noharness              unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL               no         fast  exec      99.0   100       1  x3      16384      0.0     99.0           100.0  98.4    100.0  100.0    -     -     -        -        240.6          18.5       118.3    4a2f47435cf9  2026-09-29
qwen38-flash-next-q2-exec-harness                                      unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL               yes        fast  exec      98.0   100       1  -       16384      0.0     98.0           100.0  96.2    100.0  -        -     -     -        -        207.1          18.6       39.1     d29d79fc371c  2026-09-24
unsloth-Qwen3.8-Flash-Next-GGUF-UD-Q2_K_XL-exec-harness                unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL               yes        fast  exec      98.0   100       1  x3      16384      0.0     98.0           100.0  96.7    100.0  96.0     -     -     -        -        237.0          17.8       132.9    4a2f47435cf9  2026-09-29
qwen3.8-flash-next-iq3_s-fast-harness                                  qwen3.8-flash-next-iq3_s                                 yes-agent  fast  fast      84.72  34        1  -       3072-8192  0.0     85.3           66.7   100.0   100.0  72.2     -     91.7  62.5     100.0    614.2          30.0       47.2     97cc63ce2808  2026-10-16
qwen3.8-flash-next-iq3_s-fast-noharness                                qwen3.8-flash-next-iq3_s                                 no         fast  fast      81.94  34        1  -       3072-8192  17.6    92.9           77.8   100.0   88.9   61.1     -     83.3  62.5     100.0    295.2          29.4       42.0     97cc63ce2808  2026-10-16
C-models-bonsai-Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf-fast-harness    C:\models\bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf  yes-agent  fast  fast      79.85  130       1  -       3072-8192  0.0     80.0           90.9   87.9    69.7   70.9     -     86.4  55.7     97.5     1265.5         167.5      122.4    97cc63ce2808  2026-12-03
C-models-bonsai-Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf-fast-harness    C:\models\bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf  yes-agent  fast  fast      73.71  130       1  -       3072-8192  0.0     73.8           84.8   75.8    75.8   58.5     -     77.3  48.6     95.2     1338.5         158.2      71.6     97cc63ce2808  2026-11-30
unsloth-Qwen3.6-35B-A3B-GGUF-UD-Q4_K_XL-fast-harness-fast              unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q4_K_XL              yes-agent  fast  fast      71.73  101       1  -       3072-8192  0.0     72.3           85.7   76.2    79.2   45.8     55.4  83.3  59.5     88.7     610.9          79.1       120.7    c13dd219018f  2026-10-16
C-models-bonsai-Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf-fast-noharness  C:\models\bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf  no         fast  fast      71.52  130       1  -       3072-8192  24.6    91.8           78.8   81.8    69.7   55.8     -     63.6  55.5     95.5     891.7          139.6      41.1     97cc63ce2808  2026-11-30
unsloth-Qwen3.6-35B-A3B-GGUF-UD-Q4_K_XL-fast-harness                   unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL                  yes-agent  fast  fast      65.62  25        1  -       3072-8192  0.0     68.0           75.0   87.5    75.0   25.0     50.0  75.0  37.5     100.0    41.3           40.6       38.6     c13dd219018f  2026-10-01
unsloth-Qwen3.6-35B-A3B-GGUF-UD-Q4_K_XL-fast-noharness                 unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL                  no         fast  fast      43.75  25        1  -       3072-8192  52.0    83.3           50.0   50.0    50.0   25.0     12.5  50.0  37.5     75.0     325.6          39.9       41.5     c13dd219018f  2026-10-01
unsloth-Qwen3.8-Flash-Next-GGUF-UD-IQ4_XS-top-noharness                unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS                no         fast  top       100.0  100       1  x2      16384      0.0     100.0          100.0  100.0   100.0  100.0    -     -     -        -        40.7           14.9       144.9    43ffff4bbbf0  2026-09-29
zz-bundle2-top-harness                                                 unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS                yes        fast  top       95.83  24        1  x2      16384      4.2     100.0          100.0  91.7    100.0  -        -     -     -        -        47.3           14.3       58.2     76e0194692f2  2026-09-28
zz-hd-top-harness                                                      unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL               yes        fast  top       95.0   60        1  -       16384      1.7     96.6           -      -       95.0   95.0     -     -     -        -        148.6          18.6       112.8    d732b02367fb  2026-09-26
```

SCORE = pass@1 % (the single headline number, higher is better). run = bench
folder label; model = the model id the server reported for that run.
test = slow (code_generation and the long suite) or fast (the fast suite and
the code_execution / test_output_prediction scenarios). Fast rows compare only
with fast rows of the same scenario.
Suite rows (scenario fast / long): SCORE is the mean of the tier cells, every
skill x tier cell weighs the same; easy / medium / hard / hardest are the tier
scores over all skills, code / math / science / reading the skill scores over
all tiers; problems = items actually finished inside the time budget.
prefill-tok/s = prompt-reading speed, gen-tok/s = generation speed, both from
the server's own timings. cap = per-answer max_tokens; trunc% = share of answers
that hit it; when-complete = pass rate over the answers that did NOT hit it.
harness = no: the raw model answered. yes-agent: every item was solved by
DeepSeek Harness (dsh headless, its full default tools, same model server) and
its final message graded like a raw answer; gen-min then includes tool time.
yes (older rows / --harness-mode raw): an agent chat merely shared the server and
the raw model answered. unknown = nobody answered - set it with --set-harness.
bundle = xK: items of K calls answered in one go, all-or-nothing (--bundle K).
Rows are directly comparable only when test / scenario / problems / n / bundle /
cap / sample columns match (suite rows: same scenario and about the same
problems, the sample is a fixed order and a faster model just goes further).

