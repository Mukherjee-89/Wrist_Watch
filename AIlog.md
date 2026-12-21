# AI Assistance Log

Wrist Heart-Rate Monitoring Project

## AI tools used

- **Claude**
- **ChatGPT**
- **Gemini**
-**Deepseek**

## How I used AI

- **Claude:** Helped with an initial draft of the code, test preparation, README documentation, understanding signal-processing methods, and resolving setup issues.
- **ChatGPT:** Helped me inspect and understand the supplied project files, explain the processing pipeline in simpler terms, interpret the follow-up brief, clarify concepts such as band-pass filtering, the Hanning window, FFT, and motion-noise removal, and prepare project documentation.
- **DeepSeek** helped me examine the step-rate quality rule in the context of the brief, where an estimate within 5 BPM of the step rate must be marked as degraded.
- **Gemini** helped me in learning through image and graph generation, which assisted me in understanding how the internal mechanism and signals are working.

## What I reviewed and checked myself

- I reviewed the Python files and followed how the simulator, preprocessing, motion removal, heart-rate estimation, quality checks, and evaluation functions work together.
- I checked the pipeline logic against the simulated true heart-rate signal.
- I reviewed the code paths that align accelerometer data, fill invalid PPG samples, filter the signals, remove reference-correlated noise, estimate BPM, and assign quality flags.

## One AI suggestion or limitation I investigated

An initial AI suggestion was to use filtering to clean the PPG signal. That suggestion was too general to explain how a wrist-based heart-rate system should handle movement and changing ambient light.

I investigated the purpose of the individual processing steps rather than treating filtering as a complete solution. The project uses a band-pass filter to retain the expected heart-rate frequency range, ambient-light and accelerometer references with least-squares-based subtraction to reduce explainable interference, and a Hanning window followed by FFT-based frequency analysis to estimate the dominant heart-rate rhythm.

