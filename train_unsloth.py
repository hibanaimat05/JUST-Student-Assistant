import sys
from train_lora import main

if __name__ == "__main__":
    sys.argv.append("--unsloth")
    main()
