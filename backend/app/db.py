from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker


class Database:
    def __init__(self, settings):
        self.engine = create_engine(
            settings.connection_url(),
            pool_size=4,
            max_overflow=2,
            pool_timeout=10,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 5, "prepare_threshold": None},
            hide_parameters=True,
        )
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)

    def ready(self):
        with self.engine.connect() as connection:
            return connection.execute(text("SELECT 1")).scalar_one() == 1

    def close(self):
        self.engine.dispose()
