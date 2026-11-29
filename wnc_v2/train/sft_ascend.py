"""Use the shared C1 SFT pipeline on Ascend NPUs."""

if __package__:
    from .sft import main
else:
    from sft import main


if __name__ == "__main__":
    main(backend="npu")
