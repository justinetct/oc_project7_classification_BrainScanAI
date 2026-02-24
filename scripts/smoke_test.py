from src.config import DEVICE, PATHS, PROJECT_NAME, ensure_dirs, get_runtime_summary

def main() -> None:
    ensure_dirs()
    print(f"Project: {PROJECT_NAME}")
    print(get_runtime_summary())
    print("OK: smoke test passed")

if __name__ == "__main__":
    main()
