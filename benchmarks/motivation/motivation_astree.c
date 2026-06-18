void main(void)
{
    float x;

    /* GLOBAL ASSERTS */
    __ASTREE_global_assert((x;[-20.0,20.0]));

    __ASTREE_known_range((x;[-1.0,1.0]));

    while ((x * x) < 16.0f) {
        if (x >= 0.0f) {
        x = (x + 1.0f);
    } else {
        x = (x - 1.0f);
    }
    }
    __ASTREE_log_vars((x));
    __ASTREE_assert((
        (x >= -20.0f && x <= -4.0f)
        || (x >= 4.0f && x <= 20.0f)
    ));
}
