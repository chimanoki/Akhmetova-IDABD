#1 задание
def grade(score):
    if score < 60:
        return ('неудовлетворительно')
    elif score > 59 and score < 75:
        return ('удовлетворительно')
    elif score > 74 and score < 91:
        return ('хорошо')
    else:
        return ('отлично')
score = int(input('Enter the grade: '))
print(grade(score))


#2 задание
def solve(a, b):
    if a == 0 and a == b :
        return ('Any')
    elif a == 0 and a != b:
        return ('Error')
    else:
        x = b/a
        return (x)

a = int(input('Enter the number a: '))
b = int(input('Enter the number b: '))

print(solve(a, b))
