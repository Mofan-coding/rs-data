UCMERCED_CLASSNAME_MAPPING = {
    'denseresidential': 'dense residential', 
    'golfcourse': 'golf course', 
    'mediumresidential': 'medium residential', 
    'mobilehomepark': 'mobile home park', 
    'parkinglot': 'parking lot', 
    'sparseresidential': 'sparse residential', 
    'storagetanks': 'storage tanks', 
    'tenniscourt': 'tennis court',
}


def separate_capitalized_words(s):
    """
    Example: "DenseResidential" -> "Dense Residential"
    """
    w = ''
    w_list = []
    for char in s:
        if char.isupper():
            if w != '':
                w_list.append(w.strip())
            w = char
        else:
            w += char
    w_list.append(w)
    return ' '.join(w_list)


def convert_classname(classname):
    """
    Given a classname (original classname in benchmark datasets), convert it into
    the standard version with lowercase words separated by space.
    E.g., 'MediumResidential' -> 'medium residential'
    E.g., 'nuclear_powerplant' -> 'nuclear powerplant'
    """
    if classname in UCMERCED_CLASSNAME_MAPPING:
        return UCMERCED_CLASSNAME_MAPPING[classname]
    classname = separate_capitalized_words(classname)
    classname = classname.replace('_', ' ').lower()
    return classname
