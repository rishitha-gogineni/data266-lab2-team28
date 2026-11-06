from .describe_assets import describe
from .index import build_index
from .ingest import ingest
from .verify import verify


def build():
    ingest()
    describe()
    build_index()
    verify()


if __name__ == "__main__":
    build()
