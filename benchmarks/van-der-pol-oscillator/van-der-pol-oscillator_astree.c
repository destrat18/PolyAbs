void main(void)
{
    float x;
    float y;
    float u;
    float dx;
    float a;
    float x1;
    float y1;
    float u1;
    float mu;
    float t;

    /* GLOBAL ASSERTS */
    __ASTREE_global_assert((x;[-10.0,10.0]));
    __ASTREE_global_assert((y;[-10.0,10.0]));
    __ASTREE_global_assert((u;[-10.0,10.0]));
    __ASTREE_global_assert((dx;[0.0,10.0]));
    __ASTREE_global_assert((a;[-10.0,10.0]));
    __ASTREE_global_assert((x1;[-10.0,10.0]));
    __ASTREE_global_assert((y1;[-10.0,10.0]));
    __ASTREE_global_assert((u1;[-10.0,10.0]));
    __ASTREE_global_assert((mu;[-10.0,10.0]));
    __ASTREE_global_assert((t;[-10.0,10.0]));

    __ASTREE_known_range((x;[0.0,1.0]));
    __ASTREE_known_range((y;[1.0,1.0]));
    __ASTREE_known_range((u;[1.0,1.0]));
    __ASTREE_known_range((dx;[0.2,0.2]));
    __ASTREE_known_range((a;[2.0,2.0]));
    __ASTREE_known_range((x1;[-10.0,10.0]));
    __ASTREE_known_range((y1;[-10.0,10.0]));
    __ASTREE_known_range((u1;[1.0,1.0]));
    __ASTREE_known_range((mu;[-10.0,10.0]));
    __ASTREE_known_range((t;[0.0,0.0]));

    while (x < a) {
        x1 = (x + dx);
        y1 = (y + (u * dx));
        u1 = y;
        u1 = (u1 * y);
        t = 1.0f;
        t = (t - u1);
        t = (t * mu);
        t = (t * u);
        t = (t - y);
        t = (t * dx);
        u1 = (u + t);
        x = x1;
        y = y1;
        u = u1;
    }
    __ASTREE_log_vars((x, y, u, dx, a, x1, y1, u1, mu, t));
    __ASTREE_assert((
        (x >= -10.0f && x <= 10.0f && y >= -2.0f && y <= 2.0f && u >= -10.0f && u <= 10.0f && dx >= 0.0f && dx <= 10.0f && a >= -10.0f && a <= 10.0f && x1 >= -10.0f && x1 <= 10.0f && y1 >= -10.0f && y1 <= 10.0f && u1 >= -10.0f && u1 <= 10.0f && mu >= -10.0f && mu <= 10.0f && t >= -10.0f && t <= 10.0f)
    ));
}
