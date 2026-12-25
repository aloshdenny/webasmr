"""The Hugging Face models WebASMR builds on. Every repo is gated: request access on its page first."""
VOICE = "aoxo/asmr-m1-preview"        # latest: script with inline tags -> ASMR speech (Chatterbox T3 LoRA)
VOICE_PREVIOUS = "aoxo/asmr-m0"        # the generation before it
CLAP = "aoxo/t2a-clap"                # hears ASMR sounds; used to label data and check output
