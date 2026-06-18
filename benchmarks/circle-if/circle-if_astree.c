void main(void)
{
    float x;
    float y;

    /* GLOBAL ASSERTS */
    __ASTREE_global_assert((x;[-20.0,20.0]));
    __ASTREE_global_assert((y;[-20.0,20.0]));

    __ASTREE_known_range((x;[-1.0,1.0]));
    __ASTREE_known_range((y;[-1.0,1.0]));

    while ((x * (x + (y * y))) < 16.0f) {
        if (x >= y) {
        x = (x + 1.0f);
    } else {
        y = (y + 1.0f);
    }
    }
    __ASTREE_log_vars((x, y));
    __ASTREE_assert((
        (x >= -20.0f && x <= -7.5f && y >= -5.0f && y <= 5.0f)
        || (x >= -7.5f && x <= -3.75f && y >= -2.5f && y <= 2.5f)
        || (x >= 0.0f && x <= 2.5f && y >= -20.0f && y <= -2.5f)
        || (x >= 0.0f && x <= 2.5f && y >= 2.5f && y <= 20.0f)
        || (x >= 1.25f && x <= 2.5f && y >= -2.5f && y <= 2.5f)
        || (x >= 2.5f && x <= 20.0f && y >= -20.0f && y <= 20.0f)
    ));
}
