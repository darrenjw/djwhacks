# frequencies.py


# UK PMR446 UHF FM walkie talkies (16 channels)
def pmr_chan_to_hz(n):
    return 445993750 + n * 12500


# UK CB standard FM sets (40 channels)
def cbuk_chan_to_hz(n):
    return 27591250 + n * 10000


if __name__ == "__main__":
    print([pmr_chan_to_hz(i) for i in range(1, 17)])
    print([cbuk_chan_to_hz(i) for i in range(1, 41)])
