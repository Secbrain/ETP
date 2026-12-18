"""Run the ETP experiment on 16 distinct Linux CPU cores."""
from etp.hardware import single_thread_libraries


if __name__ == "__main__":
    single_thread_libraries()
    from run import main

    main(server=True)
