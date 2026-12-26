from pydantic import BaseModel, Field

class Student(BaseModel):
    name: str = Field(..., description="The name of the student")
    age: int = Field(..., description="The age of the student")
    grade: str = Field(..., description="The grade of the student")
    
new_student = Student(name="John Doe", age=20, grade="A")

print(new_student)  # Output: name='John Doe' age=20 grade='A'