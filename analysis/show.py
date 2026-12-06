"""Print everything recorded at one location: python -m analysis.show SESSION LOC"""
import sys

from . import records

if __name__ == "__main__":
    print(records.location_text(sys.argv[1], sys.argv[2]))
