from sqlalchemy import Column, Integer, String, Float
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()

class CollegePlacement(Base):
    __tablename__ = 'college_placement'

    id = Column(Integer, primary_key=True)
    student_name = Column(String, nullable=False)
    gender = Column(String, nullable=False)
    degree = Column(String, nullable=False)
    branch = Column(String, nullable=False)
    cgpa = Column(Float, nullable=False)
    placed = Column(String, nullable=False)

    def __repr__(self):
        return f"<CollegePlacement(student_name={self.student_name}, gender={self.gender}, degree={self.degree}, branch={self.branch}, cgpa={self.cgpa}, placed={self.placed})>"