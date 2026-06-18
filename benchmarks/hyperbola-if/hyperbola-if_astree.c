void main(void)
{
    float x;
    float y;

    /* GLOBAL ASSERTS */
    __ASTREE_global_assert((x;[-20.0,20.0]));
    __ASTREE_global_assert((y;[-20.0,20.0]));

    __ASTREE_known_range((x;[1.0,2.0]));
    __ASTREE_known_range((y;[1.0,2.0]));

    while ((x * y) < 16.0f) {
        if (x >= y) {
        x = (x + 1.0f);
    } else {
        y = (y + 1.0f);
    }
    }
    __ASTREE_log_vars((x, y));
    __ASTREE_assert((
        (x >= -20.0f && x <= -12.5f && y >= -2.5f && y <= 0.0f)
        || (x >= -20.0f && x <= -2.5f && y >= -5.0f && y <= -2.5f)
        || (x >= -20.0f && x <= -1.25f && y >= -20.0f && y <= -5.0f)
        || (x >= -12.5f && x <= -10.0f && y >= -2.5f && y <= -1.25f)
        || (x >= -10.0f && x <= -6.25f && y >= -2.5f && y <= 0.0f)
        || (x >= -1.25f && x <= 0.0f && y >= -20.0f && y <= -12.5f)
        || (x >= 0.0f && x <= 1.25f && y >= 12.5f && y <= 17.5f)
        || (x >= 0.0f && x <= 2.5f && y >= 17.5f && y <= 20.0f)
        || (x >= 1.25f && x <= 2.5f && y >= 5.0f && y <= 17.5f)
        || (x >= 2.5f && x <= 20.0f && y >= 2.5f && y <= 20.0f)
        || (x >= 6.25f && x <= 20.0f && y >= 0.0f && y <= 2.5f)
    ));
}
